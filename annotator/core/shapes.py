"""
annotator/core/shapes.py
Box annotation primitive plus YOLO (normalised cx cy w h) conversion helpers.

All coordinates are stored in *image pixel* space with (0, 0) at the top-left
corner, x1 < x2 and y1 < y2 always enforced via :meth:`Box.normalised`.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

# Source markers -- lets the UI distinguish model output from human work.
SOURCE_AUTO = "auto"
SOURCE_MANUAL = "manual"

# Smallest box we allow the user to create, in image pixels.
MIN_SIDE = 3.0


@dataclass
class Box:
    """A single axis-aligned bounding box in image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int = 0
    score: float | None = None
    source: str = SOURCE_MANUAL

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def normalised(self) -> "Box":
        """Return a copy with corners ordered so x1 < x2 and y1 < y2."""
        return replace(
            self,
            x1=min(self.x1, self.x2),
            y1=min(self.y1, self.y2),
            x2=max(self.x1, self.x2),
            y2=max(self.y1, self.y2),
        )

    def clamped(self, img_w: int, img_h: int) -> "Box":
        """Order the corners and clip the box to the image bounds."""
        b = self.normalised()
        return replace(
            b,
            x1=max(0.0, min(b.x1, float(img_w))),
            y1=max(0.0, min(b.y1, float(img_h))),
            x2=max(0.0, min(b.x2, float(img_w))),
            y2=max(0.0, min(b.y2, float(img_h))),
        )

    def is_valid(self) -> bool:
        b = self.normalised()
        return b.width >= MIN_SIDE and b.height >= MIN_SIDE

    def contains(self, x: float, y: float) -> bool:
        b = self.normalised()
        return b.x1 <= x <= b.x2 and b.y1 <= y <= b.y2

    def copy(self) -> "Box":
        return replace(self)

    # ------------------------------------------------------------------
    # YOLO serialisation
    # ------------------------------------------------------------------
    def to_yolo_line(self, img_w: int, img_h: int) -> str:
        """Serialise to a single YOLO label line: ``cls cx cy w h`` (normalised)."""
        b = self.clamped(img_w, img_h)
        cx = ((b.x1 + b.x2) / 2.0) / img_w
        cy = ((b.y1 + b.y2) / 2.0) / img_h
        w = b.width / img_w
        h = b.height / img_h
        # Guard against float drift pushing values marginally outside [0, 1].
        cx, cy, w, h = (max(0.0, min(1.0, v)) for v in (cx, cy, w, h))
        return f"{int(b.class_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"

    @staticmethod
    def from_yolo_line(line: str, img_w: int, img_h: int) -> "Box | None":
        """Parse one YOLO label line. Returns ``None`` when the line is unusable.

        Accepts an optional 6th confidence column, which some exporters emit.
        """
        parts = line.replace(",", " ").split()
        if len(parts) < 5:
            return None
        try:
            class_id = int(float(parts[0]))
            cx, cy, w, h = (float(p) for p in parts[1:5])
            score = float(parts[5]) if len(parts) >= 6 else None
        except ValueError:
            return None
        if w <= 0 or h <= 0:
            return None
        x1 = (cx - w / 2.0) * img_w
        y1 = (cy - h / 2.0) * img_h
        x2 = (cx + w / 2.0) * img_w
        y2 = (cy + h / 2.0) * img_h
        return Box(
            x1=x1, y1=y1, x2=x2, y2=y2,
            class_id=max(0, class_id),
            score=score,
            source=SOURCE_MANUAL,
        ).clamped(img_w, img_h)
