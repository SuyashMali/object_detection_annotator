"""YOLO ONNX models found in the models folder, decoded like the survey vehicle.

Any Ultralytics YOLO detect export dropped into models/ is usable. Decoding
matches the survey-vehicle runner exactly, so baseline boxes here are the boxes
the vehicle would produce for the same image:

  * a plain detect head, (batch, 4 + classes, anchors) = cx, cy, w, h, then a
    score per class, gets NMS here;
  * rows that are already x1, y1, x2, y2, score, class (an end-to-end export)
    are passed through;
  * input is plain RGB, letterboxed to 640 -- the ps_* models were trained
    without CLAHE.

The annotator labels one image at a time, so the unused slots of a batched
export (the vehicle's are batch 3) are fed black frames and their outputs
discarded. Class names come from the export's own metadata.
"""
from __future__ import annotations

import ast
import os

import cv2
import numpy as np
import onnxruntime as ort

from annotator.core.runtime import make_session

SIZE = 640
PAD = 114  # grey, as used in training
IOU = 0.7  # Ultralytics' default NMS overlap
MAX_DET = 100

MODEL_EXTS = (".onnx",)
_MIN_MODEL_BYTES = 1000  # anything smaller is a stub or pointer, not weights


def find_models(models_dir: str) -> list[str]:
    """Model file names in *models_dir*, newest first."""
    try:
        entries = os.listdir(models_dir)
    except OSError:
        return []
    found = []
    for name in entries:
        path = os.path.join(models_dir, name)
        if name.lower().endswith(MODEL_EXTS) and os.path.isfile(path):
            stat = os.stat(path)
            if stat.st_size >= _MIN_MODEL_BYTES:
                found.append((stat.st_mtime, name))
    return [name for _, name in sorted(found, key=lambda t: (-t[0], t[1].lower()))]


def _parse_names(meta: dict[str, str]) -> list[str]:
    """Ultralytics stores names as "{0: 'pothole', 1: 'damage'}"."""
    try:
        names = ast.literal_eval(meta.get("names", ""))
    except (ValueError, SyntaxError):
        return []
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names)]
    if isinstance(names, (list, tuple)):
        return [str(n) for n in names]
    return []


_names_cache: dict[tuple[str, float, int], list[str]] = {}


def model_class_names(path: str) -> list[str]:
    """Class names recorded in the export; [] when it has none."""
    stat = os.stat(path)
    key = (path, stat.st_mtime, stat.st_size)
    if key not in _names_cache:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        opts.log_severity_level = 3
        session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
        _names_cache[key] = _parse_names(session.get_modelmeta().custom_metadata_map)
    return _names_cache[key]


def letterbox(frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Scale the frame to fit 640x640 without stretching; pad the rest.

    Returns the model input (3, 640, 640) RGB 0..1 and the scale and padding
    needed to turn model coordinates back into frame coordinates.
    """
    height, width = frame.shape[:2]
    scale = min(SIZE / height, SIZE / width)
    new_w, new_h = round(width * scale), round(height * scale)
    left, top = (SIZE - new_w) // 2, (SIZE - new_h) // 2
    canvas = np.full((SIZE, SIZE, 3), PAD, np.uint8)
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(
        frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR
    )
    rgb = canvas[:, :, ::-1].transpose(2, 0, 1)  # BGR -> RGB, HWC -> CHW
    return rgb.astype(np.float32) / 255.0, scale, left, top


def decode(
    output: np.ndarray,
    scale: float,
    left: int,
    top: int,
    width: int,
    height: int,
    conf: float,
) -> np.ndarray:
    """One image's model output -> (N, 6) boxes in its pixels, strongest first."""
    if output.ndim == 2 and output.shape[1] == 6:  # end-to-end: rows already
        rows = output[output[:, 4] >= conf].astype(np.float32)
    else:  # (4 + classes, anchors): cx, cy, w, h, then a score per class
        scores = output[4:].max(axis=0)
        keep = scores >= conf
        if not keep.any():
            return np.empty((0, 6), np.float32)
        cx, cy, w, h = output[:4, keep]
        classes = output[4:, keep].argmax(axis=0)
        xyxy = np.stack((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), axis=1)
        scores = scores[keep]
        picked = cv2.dnn.NMSBoxesBatched(
            [
                [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                for x1, y1, x2, y2 in xyxy
            ],
            scores.tolist(),
            classes.tolist(),
            conf,
            IOU,
        )
        picked = np.asarray(picked, int).reshape(-1)[:MAX_DET]
        rows = np.column_stack((xyxy[picked], scores[picked], classes[picked]))
        rows = rows.astype(np.float32)
    if not len(rows):
        return np.empty((0, 6), np.float32)
    rows[:, [0, 2]] = ((rows[:, [0, 2]] - left) / scale).clip(0, width)
    rows[:, [1, 3]] = ((rows[:, [1, 3]] - top) / scale).clip(0, height)
    return rows[np.argsort(-rows[:, 4])]


class Detector:
    """The model on the best accelerator this machine has."""

    def __init__(self, path: str):
        if not os.path.isfile(path) or os.path.getsize(path) < _MIN_MODEL_BYTES:
            raise FileNotFoundError(f"Model file '{os.path.basename(path)}' is missing.")

        self.session, self.accelerator = make_session(path)
        model_input = self.session.get_inputs()[0]
        self._input = model_input.name
        batch = model_input.shape[0]
        self.batch = batch if isinstance(batch, int) else 1  # dynamic: one at a time

    def detect(self, frame_bgr: np.ndarray, conf: float) -> np.ndarray:
        """(N, 6) boxes for one image: x1, y1, x2, y2, score, class."""
        height, width = frame_bgr.shape[:2]
        tensor = np.zeros((self.batch, 3, SIZE, SIZE), np.float32)  # blank = black
        tensor[0], scale, left, top = letterbox(frame_bgr)
        output = self.session.run(None, {self._input: tensor})[0]
        return decode(output[0], scale, left, top, width, height, conf)
