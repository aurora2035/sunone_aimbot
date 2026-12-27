"""Native GPU TensorRT detector bypassing Ultralytics Python pre/post-processing overhead.

Provides metadata inspection for `.engine` files (input shape, dynamic flag, stride,
end2end flag) and a drop-in CUDA Graph + PyTorch GPU letterbox + torchvision GPU NMS
runner for static, non-NMS YOLO detection `.engine` files.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F

try:
    from torchvision.ops import nms as tv_nms
except Exception:  # pragma: no cover
    tv_nms = None


def read_engine_header_metadata(engine_path: str | Path) -> tuple[int, dict[str, Any]]:
    """Read Ultralytics JSON metadata header from a `.engine` file without loading CUDA."""
    p = Path(engine_path)
    try:
        with p.open("rb") as f:
            raw_len = f.read(4)
            if len(raw_len) < 4:
                return 0, {}
            meta_len = int(struct.unpack("<I", raw_len)[0])
            if meta_len <= 0 or meta_len > 1024 * 1024:
                return 0, {}
            raw_meta = f.read(meta_len)
            if len(raw_meta) < meta_len:
                return 0, {}
            meta = json.loads(raw_meta.decode("utf-8"))
            if isinstance(meta, dict):
                return 4 + meta_len, meta
    except Exception:
        pass
    return 0, {}


def inspect_engine_input_hw(engine_path: str | Path) -> Optional[tuple[int, int]]:
    """Return expected static `(H, W)` from `.engine` header metadata, or None if unknown/dynamic."""
    _offset, meta = read_engine_header_metadata(engine_path)
    args = meta.get("args") if isinstance(meta.get("args"), dict) else {}
    if bool(args.get("dynamic", False)):
        return None
    imgsz = meta.get("imgsz")
    if isinstance(imgsz, (list, tuple)) and len(imgsz) >= 2:
        try:
            h = int(imgsz[0])
            w = int(imgsz[1])
            if h > 0 and w > 0:
                return (h, w)
        except (TypeError, ValueError):
            pass
    elif isinstance(imgsz, (int, float)) and int(imgsz) > 0:
        v = int(imgsz)
        return (v, v)
    return None


@dataclass
class _FastBoxes:
    xyxy: np.ndarray
    cls: np.ndarray
    conf: np.ndarray


@dataclass
class _FastResult:
    boxes: _FastBoxes
    speed: dict[str, float]


class NativeTRTDetector:
    """Fast CUDA-native YOLO TensorRT runner with zero CPU resize/color-convert overhead."""

    def __init__(
        self,
        engine_path: str | Path,
        device_index: int = 0,
    ) -> None:
        if tv_nms is None:
            raise RuntimeError("torchvision.ops.nms is required for NativeTRTDetector")
        import tensorrt as trt

        self.engine_path = str(engine_path)
        self.device = torch.device(f"cuda:{int(device_index)}")
        offset, self.metadata = read_engine_header_metadata(self.engine_path)
        self.is_native_compatible = True

        # Embedded NMS or end2end engines have a different output layout and host ops;
        # guard here so caller can fall back cleanly to Ultralytics YOLO.
        args = self.metadata.get("args") if isinstance(self.metadata.get("args"), dict) else {}
        if bool(args.get("nms", False)) or bool(self.metadata.get("end2end", False)):
            raise ValueError("NativeTRTDetector requires non-NMS raw box output engine")

        self._trt_logger = trt.Logger(trt.Logger.ERROR)
        with open(self.engine_path, "rb") as f, torch.cuda.device(self.device):
            runtime = trt.Runtime(self._trt_logger)
            f.seek(offset)
            engine = runtime.deserialize_cuda_engine(f.read())
            if engine is None:
                raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")
            self.context = engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("Failed to create TensorRT execution context")

        if not hasattr(engine, "num_io_tensors"):
            raise ValueError("Legacy TensorRT <10 bindings not supported by NativeTRTDetector")

        self.input_name: Optional[str] = None
        self.input_shape: Optional[tuple[int, ...]] = None
        self.input_dtype: torch.dtype = torch.float32
        self.outputs: list[tuple[str, tuple[int, ...], torch.dtype, torch.Tensor]] = []
        self._input_tensor: Optional[torch.Tensor] = None

        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            trt_dt = engine.get_tensor_dtype(name)
            np_dt = trt.nptype(trt_dt)
            dt = torch.float16 if np_dt == np.float16 else (torch.int32 if np_dt == np.int32 else torch.float32)
            shape = tuple(int(v) for v in engine.get_tensor_shape(name))
            is_input = engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            if -1 in shape:
                raise ValueError(f"Dynamic TensorRT shape {shape} on tensor '{name}' requires Ultralytics AutoBackend")
            if is_input:
                if len(shape) != 4 or shape[0] != 1 or shape[1] != 3:
                    raise ValueError(f"Unsupported input shape {shape} on '{name}'")
                self.input_name = name
                self.input_shape = shape
                self.input_dtype = dt
                self._input_tensor = torch.zeros(shape, dtype=dt, device=self.device)
            else:
                out_t = torch.empty(shape, dtype=dt, device=self.device)
                self.outputs.append((name, shape, dt, out_t))

        if self.input_name is None or self._input_tensor is None or not self.outputs:
            raise RuntimeError("Engine missing valid input/output tensors")

        # Main detection output is the 3D (1, 4+nc, N) tensor
        self._det_idx = 0
        for idx, (_n, shp, _dt, _t) in enumerate(self.outputs):
            if len(shp) == 3 and shp[0] == 1 and shp[1] >= 5:
                self._det_idx = idx
                break
        det_shp = self.outputs[self._det_idx][1]
        if len(det_shp) != 3 or det_shp[1] < 5:
            raise ValueError(f"Unsupported YOLO output shape {det_shp}")

        self.model_h = int(self.input_shape[2])
        self.model_w = int(self.input_shape[3])
        self.engine = engine

        # Pre-allocate pinned upload buffer cache keyed by (H, W, C)
        self._pinned_src: Optional[torch.Tensor] = None
        self._pinned_shape: Optional[tuple[int, int, int]] = None
        self._letterbox_pad = torch.full(
            (1, 3, self.model_h, self.model_w),
            114.0 / 255.0,
            dtype=torch.float32,
            device=self.device,
        )

        # Capture CUDA Graph on non-blocking auxiliary streams (matches Ultralytics TensorRTBackend)
        with torch.cuda.device(self.device):
            self.context.set_tensor_address(self.input_name, self._input_tensor.data_ptr())
            for name, _shp, _dt, out_t in self.outputs:
                self.context.set_tensor_address(name, out_t.data_ptr())
            self._stream = torch.cuda.Stream(self.device)
            aux = [torch.cuda.Stream(self.device) for _ in range(int(engine.num_aux_streams))]
            if aux:
                self.context.set_aux_streams([s.cuda_stream for s in aux])
            self._aux_streams = aux
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(self._stream):
                ok = self.context.execute_async_v3(self._stream.cuda_stream)
                self._stream.synchronize()
                with torch.cuda.graph(graph, stream=self._stream, capture_error_mode="thread_local"):
                    ok &= self.context.execute_async_v3(self._stream.cuda_stream)
            if not ok:
                raise RuntimeError("CUDA Graph capture failed for TensorRT engine")
            self._graph = graph

            # Pre-warm GPU NMS & postprocess kernels once so first live frame with boxes has zero JIT jitter
            with torch.cuda.stream(self._stream):
                dummy_boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]], dtype=torch.float32, device=self.device)
                dummy_scores = torch.tensor([0.9], dtype=torch.float32, device=self.device)
                _ = tv_nms(dummy_boxes, dummy_scores, 0.5)
                self._stream.synchronize()

    def _upload_image_gpu(self, image: np.ndarray) -> torch.Tensor:
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError(f"Expected HxWx3/4 image, got {image.shape}")
        shp = image.shape
        if self._pinned_src is None or self._pinned_shape != shp:
            self._pinned_src = torch.empty(shp, dtype=torch.uint8, pin_memory=True)
            self._pinned_shape = shp
        # Copy CPU numpy array into pinned staging memory only when needed, avoiding duplicate contiguous copy.
        src = image if image.flags.c_contiguous else np.ascontiguousarray(image)
        self._pinned_src.copy_(torch.from_numpy(src))
        return self._pinned_src.to(self.device, non_blocking=True)

    @torch.inference_mode()
    def predict_frame(
        self,
        image: np.ndarray,
        conf: float = 0.2,
        iou: float = 0.50,
        max_det: int = 32,
        input_is_rgb: bool = False,
    ) -> _FastResult:
        t0 = time.perf_counter()
        h0, w0 = int(image.shape[0]), int(image.shape[1])

        # Ultralytics-exact letterbox geometry
        gain = min(self.model_h / float(h0), self.model_w / float(w0))
        new_w = int(round(w0 * gain))
        new_h = int(round(h0 * gain))
        dw = (self.model_w - new_w) * 0.5
        dh = (self.model_h - new_h) * 0.5
        top = int(round(dh - 0.1))
        left = int(round(dw - 0.1))

        with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
            gpu_raw = self._upload_image_gpu(image)
            if gpu_raw.shape[2] == 4:
                gpu_raw = gpu_raw[:, :, :3]
            if not input_is_rgb:
                gpu_raw = torch.flip(gpu_raw, dims=(2,))

            # Convert HWC uint8 -> NCHW float in [0, 1]
            x = gpu_raw.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32).mul_(1.0 / 255.0)
            if (new_h, new_w) != (h0, w0):
                x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)

            if top == 0 and left == 0 and new_h == self.model_h and new_w == self.model_w:
                if self.input_dtype == torch.float16:
                    self._input_tensor.copy_(x.half())
                else:
                    self._input_tensor.copy_(x)
            else:
                canvas = self._letterbox_pad.clone()
                canvas[:, :, top : top + new_h, left : left + new_w] = x
                if self.input_dtype == torch.float16:
                    self._input_tensor.copy_(canvas.half())
                else:
                    self._input_tensor.copy_(canvas)

            t1 = time.perf_counter()
            self._graph.replay()
            t2 = time.perf_counter()

            # Decode raw (1, 4+nc, N) directly on the same CUDA stream
            det_raw = self.outputs[self._det_idx][3][0].float()  # (4+nc, N)
            pred = det_raw.transpose(0, 1)  # (N, 4+nc)
            nc = pred.shape[1] - 4
            cls_scores = pred[:, 4:]
            conf_t = float(conf)

            if nc == 1:
                max_scores = cls_scores[:, 0]
                mask = max_scores > conf_t
                sel = pred[mask]
                scores = max_scores[mask]
                cls_ids = torch.zeros((scores.shape[0],), dtype=torch.int64, device=self.device)
            else:
                anchor_idx, cls_ids = (cls_scores > conf_t).nonzero(as_tuple=True)
                sel = pred[anchor_idx]
                scores = cls_scores[anchor_idx, cls_ids]

            if scores.numel() == 0:
                self._stream.synchronize()
                t3 = time.perf_counter()
                return _FastResult(
                    boxes=_FastBoxes(
                        xyxy=np.zeros((0, 4), dtype=np.float32),
                        cls=np.zeros((0,), dtype=np.int64),
                        conf=np.zeros((0,), dtype=np.float32),
                    ),
                    speed={
                        "preprocess": (t1 - t0) * 1000.0,
                        "inference": (t2 - t1) * 1000.0,
                        "postprocess": (t3 - t2) * 1000.0,
                    },
                )

            # Cap before NMS for bounded worst-case GPU cost
            if scores.numel() > 300:
                top_idx = torch.topk(scores, 300).indices
                sel = sel[top_idx]
                scores = scores[top_idx]
                cls_ids = cls_ids[top_idx]

            # cx, cy, w, h -> x1, y1, x2, y2
            cx = sel[:, 0]
            cy = sel[:, 1]
            hw = sel[:, 2] * 0.5
            hh = sel[:, 3] * 0.5
            boxes_xyxy = torch.stack((cx - hw, cy - hh, cx + hw, cy + hh), dim=1)

            # Class-aware batched NMS via spatial class offset
            offsets = cls_ids.to(boxes_xyxy.dtype) * 7680.0
            keep = tv_nms(boxes_xyxy + offsets[:, None], scores, float(iou))
            if keep.numel() > int(max_det):
                keep = keep[: int(max_det)]

            boxes_kept = boxes_xyxy[keep]
            if left != 0:
                boxes_kept[:, [0, 2]] -= float(left)
            if top != 0:
                boxes_kept[:, [1, 3]] -= float(top)
            boxes_kept.div_(gain)
            boxes_kept[:, [0, 2]].clamp_(0.0, float(w0))
            boxes_kept[:, [1, 3]].clamp_(0.0, float(h0))

            out_xyxy = boxes_kept.detach().cpu().numpy().astype(np.float32, copy=False)
            out_cls = cls_ids[keep].detach().cpu().numpy().astype(np.int64, copy=False)
            out_conf = scores[keep].detach().cpu().numpy().astype(np.float32, copy=False)
            t3 = time.perf_counter()

        return _FastResult(
            boxes=_FastBoxes(xyxy=out_xyxy, cls=out_cls, conf=out_conf),
            speed={
                "preprocess": (t1 - t0) * 1000.0,
                "inference": (t2 - t1) * 1000.0,
                "postprocess": (t3 - t2) * 1000.0,
            },
        )
