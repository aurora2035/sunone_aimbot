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
from logic.trt_detector import NativeTRTDetector, inspect_engine_input_hw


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
            result = perform_detection(model, image)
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
