from __future__ import annotations

import os

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("ULTRALYTICS_ANALYTICS", "false")

import shutil
import time

import torch
from ultralytics import YOLO

try:
    from ultralytics.cfg import DEFAULT_CFG_DICT as _ULTRALYTICS_CFG
except Exception:
    _ULTRALYTICS_CFG = {}

_USE_QUANTIZE_ARG = "quantize" in _ULTRALYTICS_CFG

from logic.config_watcher import cfg
from logic.checks import run_checks
from logic.logger import logger
from logic.platform import ensure_windows_dpi_awareness
from logic.trt_detector import NativeTRTDetector, inspect_engine_input_hw, _FastBoxes, _FastResult
import numpy as np


def _device_name() -> str:
    return str(cfg.AI_device).strip().lower()


def _cuda_device_index() -> int:
    raw = _device_name()
    if raw.startswith("cuda:"):
        raw = raw.split(":", 1)[1]
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


@torch.inference_mode()
def perform_detection(model, image):
    """Run one detection on a single BGR frame and return the YOLO result."""
    if isinstance(model, NativeTRTDetector):
        return model.predict_frame(
            image,
            conf=float(cfg.AI_conf),
            iou=0.50,
            max_det=32,
        )
    ai_device = _device_name()
    use_fp16 = "cpu" not in ai_device
    kwargs = dict(
        source=image,
        imgsz=cfg.ai_model_image_size,
        conf=cfg.AI_conf,
        iou=0.50,
        device=cfg.AI_device,
        max_det=32,
        agnostic_nms=False,
        augment=False,
        vid_stride=1,
        visualize=False,
        verbose=False,
        show_boxes=False,
        show_labels=False,
        show_conf=False,
        save=False,
        show=False,
        stream=False,
        cfg="logic/game.yaml",
    )
    if _USE_QUANTIZE_ARG:
        kwargs["quantize"] = 16 if use_fp16 else None
    else:
        kwargs["half"] = use_fp16
    results = model.predict(**kwargs)
    if isinstance(results, (list, tuple)):
        return results[0] if results else None
    try:
        return next(iter(results), None)
    except TypeError:
        return results


def _merge_distant_zoom_detections(model, image):
    """Run primary detection and conditionally invoke a 2.2x center crop pass for tiny/distant heads."""
    primary = perform_detection(model, image)
    if not bool(getattr(cfg, "aim_distant_zoom", False)):
        return primary
    if image is None or not isinstance(image, np.ndarray) or image.ndim < 2:
        return primary
    h, w = int(image.shape[0]), int(image.shape[1])
    if h < 480 or w < 480:
        return primary

    # Parse primary boxes quickly
    p_xyxy = np.zeros((0, 4), dtype=np.float32)
    p_cls = np.zeros((0,), dtype=np.int64)
    p_conf = np.zeros((0,), dtype=np.float32)
    if primary is not None and getattr(primary, "boxes", None) is not None:
        bx = primary.boxes
        xy = bx.xyxy.detach().cpu().numpy() if hasattr(bx.xyxy, "detach") else np.asarray(bx.xyxy)
        cl = bx.cls.detach().cpu().numpy() if hasattr(bx.cls, "detach") else np.asarray(bx.cls)
        cf = bx.conf.detach().cpu().numpy() if hasattr(bx.conf, "detach") else np.asarray(bx.conf)
        p_xyxy = np.asarray(xy, dtype=np.float32).reshape(-1, 4)
        p_cls = np.asarray(cl, dtype=np.int64).reshape(-1)
        p_conf = np.asarray(cf, dtype=np.float32).reshape(-1)

    cx0, cy0 = w * 0.5, h * 0.5
    crop_half = 144  # 288x288 central window -> ~2.22x magnification at 640px
    x1c = max(0, int(round(cx0 - crop_half)))
    y1c = max(0, int(round(cy0 - crop_half)))
    x2c = min(w, x1c + crop_half * 2)
    y2c = min(h, y1c + crop_half * 2)
    if x2c - x1c < 128 or y2c - y1c < 128:
        return primary

    # Skip second pass when a crisp high-confidence head already sits in the central zone
    # OR all center targets are close-range large foreground boxes.
    has_good_center_head = False
    has_large_close_body = False
    for i in range(len(p_xyxy)):
        bx1, by1, bx2, by2 = p_xyxy[i]
        bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
        if not (x1c <= bcx <= x2c and y1c <= bcy <= y2c):
            continue
        bh = float(by2 - by1)
        if int(p_cls[i]) == 1 and float(p_conf[i]) >= 0.28:
            has_good_center_head = True
            break
        if int(p_cls[i]) == 0 and bh >= 120.0:
            has_large_close_body = True
    if has_good_center_head or (has_large_close_body and len(p_xyxy) >= 1):
        return primary

    crop = image[y1c:y2c, x1c:x2c]
    zoom_res = perform_detection(model, crop)
    if zoom_res is None or getattr(zoom_res, "boxes", None) is None:
        return primary
    zb = zoom_res.boxes
    z_xy = zb.xyxy.detach().cpu().numpy() if hasattr(zb.xyxy, "detach") else np.asarray(zb.xyxy)
    z_cl = zb.cls.detach().cpu().numpy() if hasattr(zb.cls, "detach") else np.asarray(zb.cls)
    z_cf = zb.conf.detach().cpu().numpy() if hasattr(zb.conf, "detach") else np.asarray(zb.conf)
    z_xyxy = np.asarray(z_xy, dtype=np.float32).reshape(-1, 4)
    z_cls = np.asarray(z_cl, dtype=np.int64).reshape(-1)
    z_conf = np.asarray(z_cf, dtype=np.float32).reshape(-1)
    if len(z_xyxy) == 0:
        return primary

    cw, ch = float(x2c - x1c), float(y2c - y1c)
    add_xyxy, add_cls, add_conf = [], [], []
    for i in range(len(z_xyxy)):
        zx1, zy1, zx2, zy2 = (float(v) for v in z_xyxy[i])
        zw, zh = zx2 - zx1, zy2 - zy1
        if zw < 3.0 or zh < 3.0:
            continue
        # Ignore giant crop-clipped edges AND oversized near-field or super-low-conf zoom ghosts;
        # keep genuine distant tiny heads & distant bodies inside the zoomed crop.
        max_dim = max(zw, zh)
        if max_dim > 92.0:
            continue
        if (zx1 <= 2.0 or zy1 <= 2.0 or zx2 >= cw - 2.0 or zy2 >= ch - 2.0) and max_dim > 36.0:
            continue
        if float(z_conf[i]) < 0.18:
            continue
        gx1, gy1, gx2, gy2 = zx1 + x1c, zy1 + y1c, zx2 + x1c, zy2 + y1c
        g_area = max(1e-6, (gx2 - gx1) * (gy2 - gy1))
        dup = False
        for j in range(len(p_xyxy)):
            if int(p_cls[j]) != int(z_cls[i]):
                continue
            ix1 = max(gx1, float(p_xyxy[j, 0]))
            iy1 = max(gy1, float(p_xyxy[j, 1]))
            ix2 = min(gx2, float(p_xyxy[j, 2]))
            iy2 = min(gy2, float(p_xyxy[j, 3]))
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            p_area = max(1e-6, float((p_xyxy[j, 2] - p_xyxy[j, 0]) * (p_xyxy[j, 3] - p_xyxy[j, 1])))
            if inter / (g_area + p_area - inter) >= 0.42:
                dup = True
                break
        if not dup:
            add_xyxy.append([gx1, gy1, gx2, gy2])
            add_cls.append(int(z_cls[i]))
            add_conf.append(float(z_conf[i]))

    if not add_xyxy:
        return primary

    m_xyxy = np.vstack([p_xyxy, np.asarray(add_xyxy, dtype=np.float32)]) if len(p_xyxy) else np.asarray(add_xyxy, dtype=np.float32)
    m_cls = np.concatenate([p_cls, np.asarray(add_cls, dtype=np.int64)]) if len(p_cls) else np.asarray(add_cls, dtype=np.int64)
    m_conf = np.concatenate([p_conf, np.asarray(add_conf, dtype=np.float32)]) if len(p_conf) else np.asarray(add_conf, dtype=np.float32)
    spd = dict(getattr(primary, "speed", {}) or {})
    z_spd = getattr(zoom_res, "speed", {}) or {}
    if z_spd:
        spd["inference"] = float(spd.get("inference", 0.0)) + float(z_spd.get("inference", 0.0))
    return _FastResult(
        boxes=_FastBoxes(xyxy=m_xyxy, cls=m_cls, conf=m_conf),
        speed=spd,
    )


def _can_rebuild_engine(model_path: str) -> str | None:
    if not model_path.lower().endswith(".engine"):
        return None
    if "cpu" in _device_name() or not torch.cuda.is_available():
        return None
    stem = os.path.splitext(model_path)[0]
    pt_path = stem + ".pt"
    if os.path.isfile(pt_path):
        return pt_path
    # Sidecar cache `<stem>_<sz>.engine` maps back to `<stem>.pt`
    if "_" in os.path.basename(stem):
        base_stem, suffix = stem.rsplit("_", 1)
        if suffix.isdigit() and os.path.isfile(base_stem + ".pt"):
            return base_stem + ".pt"
    return None


def _resolve_engine_path(model_path: str) -> str:
    """Ensure `.engine` input resolution matches `cfg.ai_model_image_size` via sidecar caching."""
    if not model_path.lower().endswith(".engine") or not os.path.isfile(model_path):
        return model_path
    req_sz = max(32, int(getattr(cfg, "ai_model_image_size", 640)))
    hw = inspect_engine_input_hw(model_path)
    if hw is None or hw == (req_sz, req_sz):
        return model_path
    stem = os.path.splitext(model_path)[0]
    sidecar = f"{stem}_{req_sz}.engine"
    if os.path.isfile(sidecar):
        side_hw = inspect_engine_input_hw(sidecar)
        if side_hw is None or side_hw == (req_sz, req_sz):
            logger.info("[Runtime] Selected size-matched TensorRT engine '%s' for imgsz=%d", sidecar, req_sz)
            return sidecar
    pt_path = _can_rebuild_engine(model_path)
    if not pt_path:
        return model_path
    logger.warning(
        "[Runtime] '%s' input size is %s while ai_model_image_size=%d; building sidecar '%s'...",
        model_path,
        hw,
        req_sz,
        sidecar,
    )
    return _rebuild_engine_from_pt(sidecar, pt_path)


def _rebuild_engine_from_pt(model_path: str, pt_path: str) -> str:
    logger.warning(
        "[Runtime] Rebuilding TensorRT engine '%s' from '%s' for current NVIDIA GPU...",
        model_path,
        pt_path,
    )
    export_kwargs = dict(
        format="engine",
        imgsz=cfg.ai_model_image_size,
        dynamic=False,
        nms=False,
        simplify=True,
        workspace=4.0,
        device=cfg.AI_device,
    )
    if _USE_QUANTIZE_ARG:
        export_kwargs["quantize"] = 16
    else:
        export_kwargs["half"] = True

    same_stem = os.path.splitext(os.path.abspath(model_path))[0] == os.path.splitext(os.path.abspath(pt_path))[0]
    temp_pt = None
    src_pt = pt_path
    if not same_stem:
        # Preserve existing `<stem>.pt` / `<stem>.engine` when building a sidecar sized `.engine`.
        temp_pt = os.path.splitext(model_path)[0] + ".tmp.pt"
        shutil.copyfile(pt_path, temp_pt)
        src_pt = temp_pt

    try:
        exported = str(YOLO(src_pt, task="detect").export(**export_kwargs))
        for tmp_sidecar in (os.path.splitext(src_pt)[0] + ".onnx", os.path.splitext(pt_path)[0] + ".onnx"):
            if os.path.isfile(tmp_sidecar):
                try:
                    os.remove(tmp_sidecar)
                except OSError:
                    pass
        if exported and os.path.isfile(exported) and os.path.abspath(exported) != os.path.abspath(model_path):
            os.replace(exported, model_path)
    finally:
        if temp_pt and os.path.isfile(temp_pt):
            try:
                os.remove(temp_pt)
            except OSError:
                pass
    return model_path


def _load_model_with_trt_recovery(model_path: str, warmup_image=None):
    active_path = _resolve_engine_path(model_path)

    def _try_native_trt(target_path: str):
        if not target_path.lower().endswith(".engine"):
            return None
        if "cpu" in _device_name() or cfg.AI_enable_AMD or not torch.cuda.is_available():
            return None
        if inspect_engine_input_hw(target_path) is None:
            # Skip direct TRT path for dynamic/mocked dummy files that lack Ultralytics engine headers.
            return None
        det = NativeTRTDetector(target_path, device_index=_cuda_device_index())
        img = warmup_image
        if img is None:
            import numpy as np
            sz = max(32, int(getattr(cfg, "ai_model_image_size", 640)))
            img = np.zeros((sz, sz, 3), dtype=np.uint8)
        perform_detection(det, img)
        logger.info("[Runtime] Native CUDA-Graph TensorRT runner active (%s @ %dx%d)", target_path, det.model_w, det.model_h)
        return det

    def _load_and_warm(target_path: str):
        try:
            native_det = _try_native_trt(target_path)
            if native_det is not None:
                return native_det
        except Exception as native_exc:
            logger.debug("[Runtime] Native TRT fast-path unavailable (%s), trying Ultralytics backend", native_exc)

        m = YOLO(target_path, task="detect")
        img = warmup_image
        if img is None and target_path.lower().endswith(".engine"):
            import numpy as np
            sz = max(32, int(getattr(cfg, "ai_model_image_size", 640)))
            img = np.zeros((sz, sz, 3), dtype=np.uint8)
        if img is not None:
            perform_detection(m, img)
            if "cpu" not in _device_name() and not cfg.AI_enable_AMD:
                torch.cuda.synchronize()
            logger.info("[Runtime] Model warmup complete")
        return m

    if not os.path.isfile(active_path):
        pt_path = _can_rebuild_engine(active_path)
        if pt_path:
            _rebuild_engine_from_pt(active_path, pt_path)
        return _load_and_warm(active_path)

    try:
        return _load_and_warm(active_path)
    except Exception as exc:
        pt_path = _can_rebuild_engine(active_path)
        if not pt_path:
            raise
        logger.warning(f"[Runtime] Existing TensorRT engine failed to load on this GPU ({exc}); rebuilding...")
        _rebuild_engine_from_pt(active_path, pt_path)
        return _load_and_warm(active_path)


def warmup(model, image):
    """Compile kernels / allocate buffers before the first live frame."""
    if image is None:
        return
    try:
        perform_detection(model, image)
        if "cpu" not in _device_name() and not cfg.AI_enable_AMD:
            torch.cuda.synchronize()
        logger.info("[Runtime] Model warmup complete")
    except Exception as exc:
        logger.warning(f"[Runtime] Warmup failed (continuing): {exc}")


def init():
    ensure_windows_dpi_awareness()
    run_checks()
    from logic.capture import capture
    from logic.visual import visuals
    from logic.frame_parser import frameParser
    from logic.hotkeys_watcher import hotkeys_watcher
    from logic.mouse import mouse
    from logic.buttons import Buttons
    from logic.session_diag import session_diag
    from logic.shooting import shooting

    # Let the capture thread produce its first frame, then load & warm up the model
    # (auto-rebuilding .engine from .pt if swapped to a different NVIDIA GPU)
    warmup_image, _ = capture.get_frame_with_time()
    mouse.refresh_monitor_size()
    mouse.update_settings()
    is_admin = bool(getattr(mouse, "_is_admin", True))
    logger.info(
        "[Runtime] admin=%s | lock_track=%s | switch_target=%s | targeting=%s | auto_aim=%s | pause=%s",
        is_admin,
        Buttons.describe(str(getattr(cfg, "hotkey_lock_track", "None"))),
        Buttons.describe(str(getattr(cfg, "hotkey_switch_target", "None"))),
        Buttons.describe(str(getattr(cfg, "hotkey_targeting", "None"))),
        bool(getattr(cfg, "mouse_auto_aim", False)),
        Buttons.describe(str(getattr(cfg, "hotkey_pause", "F3"))),
    )
    if not is_admin and os.name == "nt":
        logger.warning(
            "[Runtime] Running without Administrator privileges; if your game runs elevated (e.g. Overwatch/OWNeacClient), "
            "run run_makcu.bat as Administrator so Windows UIPI never blocks hotkeys (mouse buttons also try MAKCU serial fallback)."
        )
    if getattr(cfg, "diag_lock_track_log", True):
        session_diag.enable(base_dir="logs", cfg=cfg, capture=capture, mouse=mouse)

    try:
        model = _load_model_with_trt_recovery(f"models/{cfg.AI_model_name}", warmup_image=warmup_image)
    except Exception as e:
        logger.error(f"An error occurred when loading the AI model:\n{e}")
        raise SystemExit(0)

    last_log = time.perf_counter()
    frames = 0
    infer_ms_total = 0.0
    try:
        while True:
            image, frame_time = capture.get_frame_with_time()
            if image is None:
                continue

            raw_image = image
            if cfg.circle_capture:
                image = capture.convert_to_circle(raw_image)

            if hotkeys_watcher.app_pause != 0:
                visuals.clear()
                shooting.submit(False, False)
                mouse.notify_no_target(frame_time, grace_ms=0.0, allow_recoil=False)
                if hasattr(mouse, "consume_switch_target_trigger"):
                    mouse.consume_switch_target_trigger()
                if cfg.show_window or cfg.show_overlay:
                    visuals.submit_frame(image)
                continue

            infer_start = time.perf_counter()
            result = _merge_distant_zoom_detections(model, image)
            infer_done = time.perf_counter()

            # Use the frame capture timestamp, not the post-inference time, so the
            # controller's dt reflects the real spacing between observations.
            frameParser.parse(
                result,
                timestamp=frame_time if frame_time is not None else infer_start,
                image=raw_image,
            )

            if cfg.show_window or cfg.show_overlay:
                visuals.submit_frame(image)

            frames += 1
            infer_ms_total += (infer_done - infer_start) * 1000.0
            now = time.perf_counter()
            if now - last_log >= 5.0:
                elapsed = now - last_log
                logger.info(
                    "[Runtime] loop_fps=%.1f capture_fps=%.1f infer_ms=%.2f",
                    frames / elapsed, capture.capture_fps_estimate(), infer_ms_total / max(frames, 1),
                )
                last_log = now
                frames = 0
                infer_ms_total = 0.0
    finally:
        session_diag.stop(timeout=1.5)


if __name__ == "__main__":
    init()
