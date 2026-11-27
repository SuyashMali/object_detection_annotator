"""Background baseline-annotation worker.

Runs the pothole model over the images the user asked for -- a fresh import, the
Auto-label button, or one image on demand -- and emits boxes to seed annotations
the user then refines. Never started implicitly: see ui.main_window.
"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from annotator.core.detector import Detector
from annotator.core.shapes import Box, SOURCE_AUTO


def read_image_bgr(path: str) -> np.ndarray | None:
    """Read an image as BGR, tolerating non-ASCII paths that cv2.imread rejects."""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        if buf.size == 0:
            return None
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img if img is not None and img.size else None
    except Exception:
        return None


class AutoLabelWorker(QThread):
    """Detects on a list of images, emitting results one image at a time."""

    # done_count, total, current image name
    progress = Signal(int, int, str)
    # image name, list[Box]
    imageDone = Signal(str, list)
    # images processed, boxes found, accelerator label
    completed = Signal(int, int, str)
    failed = Signal(str)

    def __init__(
        self,
        model_path: str,
        conf_threshold: float,
        target_class_id: int,
        image_paths: list[tuple[str, str]],  # (image name, absolute path)
        class_map: dict[int, int] | None = None,  # model class -> project class
        parent=None,
    ):
        super().__init__(parent)
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.target_class_id = target_class_id
        self.class_map = class_map
        self.image_paths = image_paths
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    # ------------------------------------------------------------------
    def run(self) -> None:
        try:
            detector = Detector(self.model_path)
        except FileNotFoundError as exc:
            self.failed.emit(f"{exc}\nSee 'Add a model' in README.md, then try again.")
            return
        except Exception as exc:
            self.failed.emit(f"Could not load the model: {exc}")
            return

        total = len(self.image_paths)
        processed = 0
        found = 0

        for name, path in self.image_paths:
            if self._cancel:
                break
            self.progress.emit(processed, total, name)

            frame = read_image_bgr(path)
            if frame is None:
                processed += 1
                continue

            try:
                boxes = self._detect(detector, frame)
            except Exception:
                # A single bad frame must not kill the whole batch.
                processed += 1
                continue

            found += len(boxes)
            processed += 1
            self.imageDone.emit(name, boxes)

        self.progress.emit(processed, total, "")
        self.completed.emit(processed, found, detector.accelerator.label)

    # ------------------------------------------------------------------
    def _detect(self, detector: Detector, frame_bgr: np.ndarray) -> list[Box]:
        orig_h, orig_w = frame_bgr.shape[:2]
        rows = detector.detect(frame_bgr, self.conf_threshold)

        out: list[Box] = []
        for x1, y1, x2, y2, score, cls in rows:
            class_id = self.target_class_id
            if self.class_map is not None:
                class_id = self.class_map.get(int(cls), self.target_class_id)
            box = Box(
                x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                class_id=class_id,
                score=float(score),
                source=SOURCE_AUTO,
            ).clamped(orig_w, orig_h)
            if box.is_valid():
                out.append(box)
        return out
