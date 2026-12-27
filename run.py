from __future__ import annotations

import os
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


def _device_name() -> str:
    return str(cfg.AI_device).strip().lower()


@torch.inference_mode()
def perform_detection(model, image):
    """Run one detection on a single BGR frame and return the YOLO result."""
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
    pt_path = os.path.splitext(model_path)[0] + ".pt"
    return pt_path if os.path.isfile(pt_path) else None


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
    exported = str(YOLO(pt_path, task="detect").export(**export_kwargs))
    onnx_sidecar = os.path.splitext(pt_path)[0] + ".onnx"
    if os.path.isfile(onnx_sidecar):
        try:
            os.remove(onnx_sidecar)
        except OSError:
            pass
    if exported and os.path.isfile(exported) and os.path.abspath(exported) != os.path.abspath(model_path):
        os.replace(exported, model_path)
    return model_path


def _load_model_with_trt_recovery(model_path: str, warmup_image=None):
    def _load_and_warm():
        m = YOLO(model_path, task="detect")
        img = warmup_image
        if img is None and model_path.lower().endswith(".engine"):
            import numpy as np
            sz = max(32, int(getattr(cfg, "ai_model_image_size", 640)))
            img = np.zeros((sz, sz, 3), dtype=np.uint8)
        if img is not None:
            perform_detection(m, img)
            if "cpu" not in _device_name() and not cfg.AI_enable_AMD:
                torch.cuda.synchronize()
            logger.info("[Runtime] Model warmup complete")
        return m

    if not os.path.isfile(model_path):
        pt_path = _can_rebuild_engine(model_path)
        if pt_path:
            _rebuild_engine_from_pt(model_path, pt_path)
        return _load_and_warm()

    try:
        return _load_and_warm()
    except Exception as exc:
        pt_path = _can_rebuild_engine(model_path)
        if not pt_path:
            raise
        logger.warning(f"[Runtime] Existing TensorRT engine failed to load on this GPU ({exc}); rebuilding...")
        _rebuild_engine_from_pt(model_path, pt_path)
        return _load_and_warm()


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
                mouse.notify_no_target(frame_time, grace_ms=0.0)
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
