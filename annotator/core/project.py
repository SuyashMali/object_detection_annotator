"""
annotator/core/project.py
Dataset project: on-disk layout, class list, image roster and YOLO26 label I/O.

Layout created for a new project (directly consumable by Ultralytics YOLO26):

    <root>/
        data.yaml          # dataset descriptor (path / train / val / nc / names)
        classes.txt        # one class name per line, index == line number
        images/            # image files
        labels/            # <image-stem>.txt YOLO labels
        .annotool.json     # tool-only state (which images were auto-labelled)

An existing folder that already holds loose image files is also accepted: the
folder itself becomes the image directory and ``labels/`` is created beside it.
"""
from __future__ import annotations

import json
import os
import re
import shutil

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

DEFAULT_CLASSES = ["pothole"]

STATE_FILE = ".annotool.json"
CLASSES_FILE = "classes.txt"
DATA_YAML = "data.yaml"

# Distinguishable, light-theme-friendly outline colours, cycled per class index.
CLASS_COLORS = [
    "#D62728", "#1F77B4", "#2CA02C", "#FF7F0E", "#9467BD",
    "#8C564B", "#E377C2", "#17BECF", "#BCBD22", "#5B6779",
]


def class_color(class_id: int) -> str:
    return CLASS_COLORS[class_id % len(CLASS_COLORS)]


def is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS


class ProjectError(Exception):
    """Raised for unusable project folders."""


class Project:
    """Owns one annotation dataset on disk."""

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        self.images_dir = os.path.join(self.root, "images")
        self.labels_dir = os.path.join(self.root, "labels")
        self.classes: list[str] = []
        self.images: list[str] = []          # file names, sorted
        self._autolabelled: set[str] = set()  # image names already run through the model

    # ------------------------------------------------------------------
    # Open / create
    # ------------------------------------------------------------------
    @classmethod
    def create(cls, root: str, classes: list[str] | None = None) -> "Project":
        """Create (or adopt) a project folder and write the standard layout."""
        proj = cls(root)
        os.makedirs(proj.images_dir, exist_ok=True)
        os.makedirs(proj.labels_dir, exist_ok=True)
        proj.classes = list(classes or DEFAULT_CLASSES)
        proj._write_class_files()
        proj._save_state()
        proj.rescan()
        return proj

    @classmethod
    def open(cls, root: str) -> "Project":
        """Open an existing project folder.

        Falls back to treating *root* itself as the image directory when there
        is no ``images/`` subfolder but the folder does contain images.
        """
        if not os.path.isdir(root):
            raise ProjectError(f"Not a folder: {root}")

        proj = cls(root)
        has_images_dir = os.path.isdir(proj.images_dir)
        if not has_images_dir:
            loose = [f for f in os.listdir(proj.root) if is_image(f)]
            if loose:
                # Adopt a plain folder of images in place.
                proj.images_dir = proj.root
                proj.labels_dir = os.path.join(proj.root, "labels")
            else:
                # Empty/new folder -> lay out the standard structure.
                os.makedirs(proj.images_dir, exist_ok=True)
        os.makedirs(proj.labels_dir, exist_ok=True)

        proj.classes = proj._read_classes()
        if not proj.classes:
            proj.classes = list(DEFAULT_CLASSES)
            proj._write_class_files()
        proj._load_state()
        proj.rescan()
        return proj

    # ------------------------------------------------------------------
    # Class list persistence
    # ------------------------------------------------------------------
    def _read_classes(self) -> list[str]:
        """Prefer classes.txt; fall back to parsing names out of data.yaml."""
        txt = os.path.join(self.root, CLASSES_FILE)
        if os.path.exists(txt):
            with open(txt, "r", encoding="utf-8") as fh:
                names = [ln.strip() for ln in fh if ln.strip()]
            if names:
                return names

        yml = os.path.join(self.root, DATA_YAML)
        if os.path.exists(yml):
            return self._parse_yaml_names(yml)
        return []

    @staticmethod
    def _parse_yaml_names(path: str) -> list[str]:
        """Minimal `names:` extractor supporting both YAML list and dict forms.

        Deliberately dependency-free -- the app does not ship PyYAML.
        """
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()

        # Inline flow form:  names: ['a', 'b']
        for ln in lines:
            m = re.match(r"^\s*names\s*:\s*\[(.*)\]\s*$", ln)
            if m:
                inner = m.group(1)
                return [p.strip().strip("'\"") for p in inner.split(",") if p.strip()]

        # Block form: either "- name" items or "0: name" mappings.
        out: list[dict] = []
        in_names = False
        for ln in lines:
            if re.match(r"^\s*names\s*:\s*$", ln):
                in_names = True
                continue
            if in_names:
                if re.match(r"^\s*-\s+", ln):
                    out.append({"i": len(out), "n": re.sub(r"^\s*-\s+", "", ln).strip().strip("'\"")})
                    continue
                m = re.match(r"^\s*(\d+)\s*:\s*(.+?)\s*$", ln)
                if m:
                    out.append({"i": int(m.group(1)), "n": m.group(2).strip().strip("'\"")})
                    continue
                if ln.strip() and not ln.startswith((" ", "\t")):
                    break  # dedented to a new top-level key
        out.sort(key=lambda d: d["i"])
        return [d["n"] for d in out]

    def _write_class_files(self) -> None:
        """Rewrite classes.txt and data.yaml from :attr:`classes`."""
        with open(os.path.join(self.root, CLASSES_FILE), "w", encoding="utf-8") as fh:
            fh.write("\n".join(self.classes) + "\n")

        img_rel = os.path.relpath(self.images_dir, self.root).replace(os.sep, "/")
        names_block = "\n".join(f"  {i}: {n}" for i, n in enumerate(self.classes))
        with open(os.path.join(self.root, DATA_YAML), "w", encoding="utf-8") as fh:
            fh.write(
                "# YOLO26 dataset descriptor -- generated by the Pothole "
                "Survey annotation tool.\n"
                "# Train / val point at the same folder; split them before "
                "training if you need a held-out set.\n"
                f"path: {self.root}\n"
                f"train: {img_rel}\n"
                f"val: {img_rel}\n"
                f"nc: {len(self.classes)}\n"
                "names:\n"
                f"{names_block}\n"
            )

    # ------------------------------------------------------------------
    # Tool state
    # ------------------------------------------------------------------
    def _state_path(self) -> str:
        return os.path.join(self.root, STATE_FILE)

    def _load_state(self) -> None:
        try:
            with open(self._state_path(), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self._autolabelled = set(data.get("autolabelled", []))
        except (OSError, ValueError, json.JSONDecodeError):
            self._autolabelled = set()

    def _save_state(self) -> None:
        try:
            with open(self._state_path(), "w", encoding="utf-8") as fh:
                json.dump({"autolabelled": sorted(self._autolabelled)}, fh, indent=2)
        except OSError:
            pass  # state is a convenience, never fail the edit over it

    def is_autolabelled(self, name: str) -> bool:
        return name in self._autolabelled

    def mark_autolabelled(self, name: str) -> None:
        self._autolabelled.add(name)
        self._save_state()

    def pending_autolabel(self) -> list[str]:
        """Images that have never been run through the model."""
        return [n for n in self.images if n not in self._autolabelled]

    # ------------------------------------------------------------------
    # Images
    # ------------------------------------------------------------------
    def rescan(self) -> None:
        try:
            entries = os.listdir(self.images_dir)
        except OSError:
            entries = []
        self.images = sorted(
            (f for f in entries if is_image(f) and os.path.isfile(os.path.join(self.images_dir, f))),
            key=lambda s: s.lower(),
        )

    def image_path(self, name: str) -> str:
        return os.path.join(self.images_dir, name)

    def label_path(self, name: str) -> str:
        return os.path.join(self.labels_dir, os.path.splitext(name)[0] + ".txt")

    def _unique_name(self, name: str) -> str:
        """Avoid clobbering an existing image with the same file name."""
        stem, ext = os.path.splitext(name)
        candidate, n = name, 1
        while os.path.exists(os.path.join(self.images_dir, candidate)):
            candidate = f"{stem}_{n}{ext}"
            n += 1
        return candidate

    def add_images(self, paths: list[str]) -> tuple[list[str], list[str]]:
        """Copy *paths* into the project. Returns (added names, skipped paths)."""
        added: list[str] = []
        skipped: list[str] = []
        for src in paths:
            if not (os.path.isfile(src) and is_image(src)):
                skipped.append(src)
                continue
            try:
                # Already inside the dataset -- just pick it up on rescan.
                if os.path.dirname(os.path.abspath(src)) == self.images_dir:
                    added.append(os.path.basename(src))
                    continue
                dest_name = self._unique_name(os.path.basename(src))
                shutil.copy2(src, os.path.join(self.images_dir, dest_name))
                added.append(dest_name)
            except OSError:
                skipped.append(src)
        self.rescan()
        return added, skipped

    def delete_images(self, names: list[str]) -> int:
        """Delete images *and* their label files. Returns the count removed."""
        removed = 0
        for name in names:
            try:
                img = self.image_path(name)
                if os.path.exists(img):
                    os.remove(img)
                    removed += 1
                lbl = self.label_path(name)
                if os.path.exists(lbl):
                    os.remove(lbl)
            except OSError:
                continue
            self._autolabelled.discard(name)
        self._save_state()
        self.rescan()
        return removed

    # ------------------------------------------------------------------
    # Annotation I/O
    # ------------------------------------------------------------------
    def load_annotations(self, name: str, img_w: int, img_h: int) -> list:
        from annotator.core.shapes import Box

        path = self.label_path(name)
        if not os.path.exists(path):
            return []
        boxes = []
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    box = Box.from_yolo_line(line, img_w, img_h)
                    if box is not None and box.is_valid():
                        boxes.append(box)
        except OSError:
            return []
        return boxes

    def save_annotations(self, name: str, boxes: list, img_w: int, img_h: int) -> None:
        """Write labels for *name*.

        An image with no boxes still gets an empty .txt file: YOLO treats that
        as an explicit background/negative sample rather than missing data.
        """
        os.makedirs(self.labels_dir, exist_ok=True)
        path = self.label_path(name)
        lines = [b.to_yolo_line(img_w, img_h) for b in boxes if b.is_valid()]
        tmp = path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + ("\n" if lines else ""))
            os.replace(tmp, path)  # atomic -- never leave a half-written label
        except OSError:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            raise

    def annotation_count(self, name: str) -> int:
        """Number of label lines for *name*, or -1 when no label file exists."""
        path = self.label_path(name)
        if not os.path.exists(path):
            return -1
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return sum(1 for ln in fh if ln.strip() and not ln.startswith("#"))
        except OSError:
            return -1

    # ------------------------------------------------------------------
    # Classes
    # ------------------------------------------------------------------
    def add_class(self, name: str) -> int:
        name = name.strip()
        if not name:
            raise ProjectError("Class name cannot be empty.")
        if name in self.classes:
            raise ProjectError(f"Class '{name}' already exists.")
        self.classes.append(name)
        self._write_class_files()
        return len(self.classes) - 1

    def rename_class(self, index: int, new_name: str) -> None:
        new_name = new_name.strip()
        if not new_name:
            raise ProjectError("Class name cannot be empty.")
        if not 0 <= index < len(self.classes):
            raise ProjectError("No such class.")
        if new_name in self.classes and self.classes[index] != new_name:
            raise ProjectError(f"Class '{new_name}' already exists.")
        self.classes[index] = new_name
        self._write_class_files()  # indices unchanged -> labels untouched

    def delete_class(self, index: int) -> int:
        """Delete a class and remap every label file.

        Boxes of the deleted class are dropped; higher class indices shift down
        by one so the remaining labels stay aligned with the class list.
        Returns the number of annotations removed.
        """
        if not 0 <= index < len(self.classes):
            raise ProjectError("No such class.")
        if len(self.classes) <= 1:
            raise ProjectError("A dataset needs at least one class.")

        dropped = 0
        for name in self.images:
            path = self.label_path(name)
            if not os.path.exists(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    lines = [ln.strip() for ln in fh if ln.strip()]
            except OSError:
                continue

            out: list[str] = []
            for ln in lines:
                parts = ln.split()
                if not parts:
                    continue
                try:
                    cls = int(float(parts[0]))
                except ValueError:
                    continue
                if cls == index:
                    dropped += 1
                    continue
                if cls > index:
                    parts[0] = str(cls - 1)
                out.append(" ".join(parts))

            try:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(out) + ("\n" if out else ""))
            except OSError:
                continue

        self.classes.pop(index)
        self._write_class_files()
        return dropped

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    def stats(self) -> dict:
        """Dataset totals for the status bar."""
        labelled = 0
        total_boxes = 0
        per_class = [0] * len(self.classes)
        for name in self.images:
            path = self.label_path(name)
            if not os.path.exists(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    lines = [ln for ln in fh if ln.strip()]
            except OSError:
                continue
            if lines:
                labelled += 1
            for ln in lines:
                total_boxes += 1
                try:
                    cid = int(float(ln.split()[0]))
                except (ValueError, IndexError):
                    continue
                if 0 <= cid < len(per_class):
                    per_class[cid] += 1
        return {
            "images": len(self.images),
            "labelled": labelled,
            "boxes": total_boxes,
            "per_class": per_class,
        }
