"""Convert detector output into target decisions and aim commands.

Supports both Ultralytics ``Results`` and ``supervision.Detections``.  The
selection, tracking and aim math are delegated to pure modules
(:mod:`logic.target_selector`, :mod:`logic.tracking`, :mod:`logic.aim_engine`)
so behaviour is identical for every inference backend.
"""

from __future__ import annotations

import time

import numpy as np

from logic.config_watcher import cfg
from logic.model_classes import is_head_class
from logic.pipeline import AimPipeline
from logic.session_diag import session_diag


class Target:
    """Backward-compatible target description (pixel coordinates)."""

    def __init__(self, x, y, w, h, cls, track_id=None, confidence=1.0):
        self.cls = int(cls)
        self.x = float(x)
        self.y = float(y) if is_head_class(self.cls) else float(y) - cfg.body_y_offset * float(h)
        self.w = float(w)
        self.h = float(h)
        self.track_id = track_id
        self.confidence = float(confidence)


def _boxes_to_arrays(boxes):
    xyxy = boxes.xyxy
    if hasattr(xyxy, "detach"):
        xyxy = xyxy.detach().cpu().numpy()
    cls = boxes.cls
    if hasattr(cls, "detach"):
        cls = cls.detach().cpu().numpy()
    conf = getattr(boxes, "conf", None)
    if conf is not None and hasattr(conf, "detach"):
        conf = conf.detach().cpu().numpy()
    return xyxy, cls, conf


class FrameParser:
    def __init__(self):
        self.pipeline = AimPipeline()

    # ------------------------------------------------------------------ public
    def parse(self, result, timestamp=None, image=None):
        now = time.perf_counter() if timestamp is None else timestamp
        boxes_xyxy = np.zeros((0, 4), dtype=np.float32)
        classes = np.zeros((0,), dtype=np.int64)
        confidences = np.zeros((0,), dtype=np.float32)
        source = None

        if result is not None:
            if hasattr(result, "xyxy") and not hasattr(result, "boxes"):
                boxes_xyxy = np.asarray(result.xyxy, dtype=np.float32).reshape(-1, 4)
                cls = result.class_id if getattr(result, "class_id", None) is not None else np.zeros(len(boxes_xyxy), dtype=np.int64)
                classes = np.asarray(cls, dtype=np.int64).reshape(-1)
                conf = getattr(result, "confidence", None)
                confidences = np.ones(len(boxes_xyxy), dtype=np.float32) if conf is None else np.asarray(conf, dtype=np.float32).reshape(-1)
                source = result
            else:
                frame = result
                if not hasattr(frame, "boxes"):
                    frame = next(iter(result), None)
                if frame is not None and getattr(frame, "boxes", None) is not None:
                    boxes_xyxy, classes, confidences = _boxes_to_arrays(frame.boxes)
                    boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
                    classes = np.asarray(classes, dtype=np.int64).reshape(-1)
                    if confidences is None:
                        confidences = np.ones(len(boxes_xyxy), dtype=np.float32)
                    else:
                        confidences = np.asarray(confidences, dtype=np.float32).reshape(-1)
                    source = frame

        return self.process_arrays(boxes_xyxy, classes, confidences, now, source, image=image)

    def process_arrays(self, boxes_xyxy, classes, confidences, now, source=None, image=None):
        from logic.hotkeys_watcher import hotkeys_watcher
        from logic.mouse import mouse
        from logic.visual import visuals
        from logic.shooting import shooting

        mouse.poll_game_profile()
        aim_active = mouse.is_aim_active()
        strict_lock = mouse.is_lock_track_active()
        switch_target = (
            bool(mouse.consume_switch_target_trigger())
            if (aim_active and hasattr(mouse, "consume_switch_target_trigger"))
            else False
        )
        if (not aim_active) and hasattr(mouse, "consume_switch_target_trigger"):
            mouse.consume_switch_target_trigger()
        cam_shift_px = mouse.consume_tracker_camera_shift_px(now)
        diag_enabled = bool(session_diag.enabled)
        raw_boxes_diag = np.array(boxes_xyxy, copy=True) if diag_enabled else boxes_xyxy
        raw_classes_diag = np.array(classes, copy=True) if diag_enabled else classes
        raw_confs_diag = np.array(confidences, copy=True) if diag_enabled else confidences
        result = self.pipeline.process_detections(
            boxes_xyxy,
            classes,
            confidences,
            now,
            cfg,
            center_x=mouse.center_x,
            center_y=mouse.center_y,
            capture_w=mouse.controller.params.capture_width,
            capture_h=mouse.controller.params.capture_height,
            aim_active=aim_active,
            image_bgr=image,
            detected_game=mouse.detected_game,
            strict_lock=strict_lock,
            cam_shift_px=cam_shift_px,
            switch_target=switch_target,
        )

        active = set(hotkeys_watcher.clss or [])
        target = result.target
        if target is not None and target.cls in active:
            if cfg.show_window or cfg.show_overlay:
                self._draw_boxes(visuals, result)
            if cfg.show_window and cfg.show_detection_speed and source is not None and hasattr(source, "speed"):
                speed = source.speed
                visuals.draw_speed(speed.get("preprocess", 0.0), speed.get("inference", 0.0), speed.get("postprocess", 0.0))
            mouse.process_data({
                "x": target.x,
                "y": target.y,
                "box_x": target.box_x if target.box_x is not None else target.x,
                "box_y": target.box_y if target.box_y is not None else target.y,
                "w": target.w,
                "h": target.h,
                "cls": target.cls,
                "track_id": target.track_id,
                "lock_id": getattr(target, "lock_id", None),
                "aim_part": target.aim_part,
                "timestamp": now,
            })
        else:
            if cfg.show_window or cfg.show_overlay:
                visuals.clear()
                self._draw_boxes(visuals, result)
            grace_ms = float(getattr(cfg, "aim_lost_grace_ms", 80.0)) if aim_active else 0.0
            in_grace = bool(mouse.notify_no_target(now, grace_ms=grace_ms))
            if cfg.auto_shoot or cfg.triggerbot:
                if (
                    in_grace
                    and cfg.auto_shoot
                    and not cfg.triggerbot
                    and not cfg.mouse_auto_aim
                    and mouse.bScope
                    and mouse.get_shooting_key_state()
                ):
                    shooting.submit(mouse.bScope, True)
                else:
                    shooting.submit(False, False)
        if diag_enabled:
            session_diag.record_frame(
                now=now,
                cfg=cfg,
                mouse=mouse,
                selector=self.pipeline.selector,
                raw_boxes_xyxy=raw_boxes_diag,
                raw_classes=raw_classes_diag,
                raw_confidences=raw_confs_diag,
                result=result,
                raw_image=image,
                aim_active=aim_active,
                strict_lock=strict_lock,
                shooting_state=mouse.get_shooting_key_state(),
                switch_target=switch_target,
                cam_shift_px=cam_shift_px,
                aim_output=mouse.last_aim_output,
                dispatch_info=mouse.last_dispatch_info,
                circle_capture=bool(getattr(cfg, "circle_capture", False)),
            )
        return target

    def _draw_boxes(self, visuals, result):
        if not (cfg.show_boxes or cfg.overlay_show_boxes):
            return
        try:
            from types import SimpleNamespace
            visuals.draw_helpers(SimpleNamespace(
                xyxy=result.boxes_xyxy,
                class_id=result.classes,
                confidence=result.confidences,
            ))
        except Exception:
            pass

    def update_settings(self):
        from logic.mouse import mouse
        from logic.pipeline import selector_config_from_cfg

        self.pipeline.selector.update_config(
            selector_config_from_cfg(
                cfg,
                mouse.center_x,
                mouse.center_y,
                mouse.controller.params.capture_width,
                mouse.controller.params.capture_height,
            )
        )


frameParser = FrameParser()
