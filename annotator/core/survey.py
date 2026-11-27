"""Survey-vehicle session folders -> annotation projects.

The vehicle's recorder writes one folder per session:

    <session>/
        frames/<view>_<index>.jpg       # front, and left/right when side cameras ran
        json/frame_<index>.json         # per-frame record, schema pothole-survey/frame/*
        depth/  session.json  potholes.json  ...

Converting renames ``frames/`` to ``images/`` in place (no copies), writes
``labels/`` from the records in ``json/``, and can thin the session first:
frames left out are moved, never deleted, to ``removed/frames/`` and
``removed/json/``, mirroring the original layout so they can be put back.

The work is split so nothing changes on disk until the user agrees:
:func:`scan_session` reads, :func:`plan_conversion` decides, and
:func:`convert_session` applies. A plan describes the *final* location of
every file rather than a list of moves, so applying it again -- for example
after an interrupted conversion, even with different options -- never thins
the same session twice.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from annotator.core.project import DEFAULT_CLASSES, Project, is_image
from annotator.core.shapes import Box, SOURCE_AUTO

FRAMES_DIR = "frames"
JSON_DIR = "json"
REMOVED_DIR = "removed"
SESSION_FILE = "session.json"
SCHEMA_PREFIX = "pothole-survey/frame"
MAIN_VIEW = "front"

_FRAME_NAME = re.compile(r"^(?P<view>[A-Za-z]+)_(?P<index>\d+)$")
_RECORD_NAME = re.compile(r"_(?P<index>\d+)$")

Progress = Callable[[int, int], None]


@dataclass
class Detection:
    class_name: str
    xyxy: tuple[float, float, float, float]
    confidence: float | None


@dataclass
class SessionFile:
    name: str
    index: int | None  # frame index parsed from the file name
    view: str | None = None  # images only
    removed: bool = False  # currently under removed/


@dataclass
class Session:
    """Everything read from a session folder. Building it changes nothing."""

    root: str
    frames: list[SessionFile] = field(default_factory=list)
    records: list[SessionFile] = field(default_factory=list)
    # Images a record says the model processed: they get a label file, blank
    # when nothing was found. Images with no record stay unlabelled.
    covered: set[str] = field(default_factory=set)
    detections: dict[str, list[Detection]] = field(default_factory=dict)
    classes: list[str] = field(default_factory=list)
    unreadable_json: int = 0
    unplaced: int = 0  # detections whose image is not in the session
    # Model outputs per the records' own count. The recorder only writes a box
    # for tracks it has confirmed, so this is usually larger than the boxes.
    raw_detections: int = 0

    @property
    def box_count(self) -> int:
        return sum(len(d) for d in self.detections.values())

    @property
    def views(self) -> Counter:
        return Counter(f.view for f in self.frames if f.view)

    @property
    def side_views(self) -> list[str]:
        return sorted(v for v in self.views if v != MAIN_VIEW)


@dataclass(frozen=True)
class Options:
    every_nth: int = 1  # 1 keeps every frame
    keep_detections: bool = True  # thinning never drops a frame that has a box
    remove_views: frozenset[str] = frozenset()


@dataclass
class Plan:
    session: Session
    options: Options
    keep: list[SessionFile]
    drop: list[SessionFile]
    keep_records: list[SessionFile]
    drop_records: list[SessionFile]

    @property
    def kept_views(self) -> Counter:
        return Counter(f.view for f in self.keep if f.view)

    @property
    def boxes(self) -> int:
        return sum(len(self.session.detections.get(f.name, ())) for f in self.keep)

    @property
    def labelled(self) -> int:
        return sum(1 for f in self.keep if f.name in self.session.detections)

    @property
    def background(self) -> int:
        s = self.session
        return sum(1 for f in self.keep if f.name in s.covered and f.name not in s.detections)

    @property
    def unlabelled(self) -> int:
        return sum(1 for f in self.keep if f.name not in self.session.covered)


@dataclass
class ConversionResult:
    images: int
    moved_images: int
    moved_records: int
    labelled_images: int
    background_images: int
    boxes: int
    kept_existing: int  # label files already present and left alone


# ----------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------
def _read_json(path: str) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _json_files(folder: str) -> list[str]:
    try:
        return sorted(f for f in os.listdir(folder) if f.lower().endswith(".json"))
    except OSError:
        return []


def is_survey_session(root: str) -> bool:
    """A recorder session that has not been converted yet."""
    if not os.path.isdir(os.path.join(root, FRAMES_DIR)):
        return False
    if os.path.exists(os.path.join(root, "images")):
        return False
    session = _read_json(os.path.join(root, SESSION_FILE))
    if session is not None and "session_id" in session:
        return True
    records = _json_files(os.path.join(root, JSON_DIR))
    if not records:
        return False
    first = _read_json(os.path.join(root, JSON_DIR, records[0])) or {}
    return str(first.get("schema", "")).startswith(SCHEMA_PREFIX)


# ----------------------------------------------------------------------
# Scan
# ----------------------------------------------------------------------
def _list(folder: str, wanted: Callable[[str], bool]) -> list[str]:
    try:
        return sorted(f for f in os.listdir(folder) if wanted(f))
    except OSError:
        return []


def _frame(name: str, removed: bool) -> SessionFile:
    m = _FRAME_NAME.match(os.path.splitext(name)[0])
    if not m:
        return SessionFile(name, None, None, removed)
    return SessionFile(name, int(m.group("index")), m.group("view").lower(), removed)


def _record(name: str, removed: bool) -> SessionFile:
    m = _RECORD_NAME.search(os.path.splitext(name)[0])
    return SessionFile(name, int(m.group("index")) if m else None, None, removed)


def _image_name(path: object) -> str | None:
    """'frames/front_003354.jpg' -> 'front_003354.jpg'."""
    if not path:
        return None
    folder, _, name = str(path).replace("\\", "/").rpartition("/")
    return name if folder.endswith(FRAMES_DIR) and name else None


def scan_session(root: str, progress: Progress | None = None) -> Session:
    """Read frames and records, including any already moved to removed/."""
    root = os.path.abspath(root)
    s = Session(root=root)
    removed = os.path.join(root, REMOVED_DIR)

    for folder, is_removed in ((os.path.join(root, FRAMES_DIR), False),
                               (os.path.join(removed, FRAMES_DIR), True)):
        s.frames += [_frame(n, is_removed) for n in _list(folder, is_image)]
    for folder, is_removed in ((os.path.join(root, JSON_DIR), False),
                               (os.path.join(removed, JSON_DIR), True)):
        s.records += [_record(n, is_removed) for n in _json_files(folder)]

    present = {f.name for f in s.frames}
    seen_classes: list[str] = []
    total = len(s.records)
    for i, rec in enumerate(s.records):
        if progress and i % 200 == 0:
            progress(i, total)
        folder = os.path.join(removed, JSON_DIR) if rec.removed else os.path.join(root, JSON_DIR)
        data = _read_json(os.path.join(folder, rec.name))
        if data is None or not str(data.get("schema", "")).startswith(SCHEMA_PREFIX):
            s.unreadable_json += 1
            continue

        raw = (data.get("inference") or {}).get("raw_detections")
        if isinstance(raw, int):
            s.raw_detections += raw

        cameras = data.get("cameras") or {}
        camera_image = {}
        for cam, info in cameras.items():
            name = _image_name((info or {}).get("image"))
            if name:
                camera_image[cam] = name
                if name in present:
                    s.covered.add(name)

        for det in data.get("potholes") or []:
            # v3 names the image on the detection; v2 only names the camera.
            name = _image_name(det.get("image")) or camera_image.get(det.get("camera"))
            try:
                x1, y1, x2, y2 = (float(v) for v in det["bbox_xyxy"])
            except (KeyError, TypeError, ValueError):
                s.unplaced += 1
                continue
            if name not in present:
                s.unplaced += 1
                continue
            # The vehicle's final verdict (e.g. "damage"), not the raw model class.
            class_name = str(det.get("class") or det.get("model_class") or DEFAULT_CLASSES[0])
            if class_name not in seen_classes:
                seen_classes.append(class_name)
            conf = det.get("confidence")
            s.detections.setdefault(name, []).append(
                Detection(class_name, (x1, y1, x2, y2), float(conf) if conf is not None else None)
            )
    if progress:
        progress(total, total)

    # Keep an existing class list (a resumed conversion) so indices stay stable.
    classes = Project(root)._read_classes() or list(DEFAULT_CLASSES)
    classes += sorted(c for c in seen_classes if c not in classes)
    s.classes = classes
    return s


# ----------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------
def plan_conversion(session: Session, options: Options) -> Plan:
    """Decide which frames and records stay. Pure: touches nothing on disk.

    Every nth frame is counted over the frame indices of the whole session, so
    front, left and right are thinned at the same moments. With
    ``keep_detections`` a frame index that has a box on any view being kept
    survives thinning too, so thinning only drops background frames. Files
    whose names carry no frame index are always kept.
    """
    n = max(1, int(options.every_nth))
    indices = sorted({f.index for f in session.frames if f.index is not None})
    kept_indices = set(indices[::n])
    if options.keep_detections:
        kept_indices |= {
            f.index for f in session.frames
            if f.index is not None and f.name in session.detections
            and f.view not in options.remove_views
        }

    keep, drop = [], []
    for f in session.frames:
        if f.index is None:
            keep.append(f)
        elif f.view in options.remove_views or f.index not in kept_indices:
            drop.append(f)
        else:
            keep.append(f)

    # A record goes with its frames: it moves only when every image of its
    # frame index was removed. Records with no image at all are left alone.
    with_images = {f.index for f in session.frames}
    still_used = {f.index for f in keep}
    keep_records, drop_records = [], []
    for r in session.records:
        if r.index is not None and r.index in with_images and r.index not in still_used:
            drop_records.append(r)
        else:
            keep_records.append(r)
    return Plan(session, options, keep, drop, keep_records, drop_records)


# ----------------------------------------------------------------------
# Apply
# ----------------------------------------------------------------------
def _image_size(path: str) -> tuple[int, int] | None:
    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error):
        return None
    if img is None or not img.size:
        return None
    return img.shape[1], img.shape[0]


def _place(root: str, sub: str, files: list[SessionFile], removed: bool) -> int:
    """Move each file to <root>/<sub> or <root>/removed/<sub>. Returns moves made."""
    live = os.path.join(root, sub)
    parked = os.path.join(root, REMOVED_DIR, sub)
    moved = 0
    for f in files:
        if f.removed == removed:
            continue
        src = os.path.join(parked if f.removed else live, f.name)
        dst_dir = parked if removed else live
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, f.name)
        if os.path.exists(dst):
            raise OSError(f"Refusing to overwrite {dst}")
        os.replace(src, dst)
        f.removed = removed
        moved += 1
    return moved


def convert_session(plan: Plan, progress: Progress | None = None) -> ConversionResult:
    """Move frames out, write labels/ and the class files, rename frames/ -> images/.

    The rename is last, so an interrupted conversion is re-detected and
    resumed on the next open. Label files that already exist are never touched.
    """
    s = plan.session
    root = s.root
    moved_images = _place(root, FRAMES_DIR, plan.drop, removed=True)
    moved_images += _place(root, FRAMES_DIR, plan.keep, removed=False)
    moved_records = _place(root, JSON_DIR, plan.drop_records, removed=True)
    moved_records += _place(root, JSON_DIR, plan.keep_records, removed=False)

    proj = Project(root)
    frames = os.path.join(root, FRAMES_DIR)
    os.makedirs(proj.labels_dir, exist_ok=True)
    class_index = {name: i for i, name in enumerate(s.classes)}

    labelled = background = boxes_written = kept = 0
    total = len(plan.keep)
    for i, f in enumerate(plan.keep):
        if progress and i % 200 == 0:
            progress(i, total)
        if f.name not in s.covered and f.name not in s.detections:
            continue  # no record: what the model saw is unknown, so leave it unlabelled
        path = proj.label_path(f.name)
        if os.path.exists(path):
            kept += 1
            continue
        detections = s.detections.get(f.name)
        if not detections:
            with open(path, "w", encoding="utf-8"):
                pass  # background sample
            background += 1
            continue
        size = _image_size(os.path.join(frames, f.name))
        if size is None:
            continue
        w, h = size
        boxes = [
            Box(*d.xyxy, class_id=class_index[d.class_name], score=d.confidence,
                source=SOURCE_AUTO).clamped(w, h)
            for d in detections
        ]
        proj.save_annotations(f.name, boxes, w, h)
        labelled += 1
        boxes_written += sum(1 for b in boxes if b.is_valid())
    if progress:
        progress(total, total)

    proj.classes = s.classes
    proj._write_class_files()
    os.rename(frames, proj.images_dir)

    return ConversionResult(
        images=len(plan.keep),
        moved_images=moved_images,
        moved_records=moved_records,
        labelled_images=labelled,
        background_images=background,
        boxes=boxes_written,
        kept_existing=kept,
    )
