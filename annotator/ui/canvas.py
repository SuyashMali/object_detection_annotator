"""
annotator/ui/canvas.py
Interactive annotation canvas.

Custom-painted QWidget rather than a QGraphicsView: bounding-box editing needs
pixel-exact handle hit-testing at arbitrary zoom, which is simpler to keep
correct with one explicit image<->widget transform.

Interaction
    Draw mode    : press-drag-release creates a box of the active class
    Select mode  : click selects, drag body moves, drag a handle resizes
    Pan          : middle-drag, or hold Space and drag
    Zoom         : wheel, or Ctrl+= / Ctrl+-  (F fits the image)
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QPoint, QPointF, QRect, QRectF, Signal
from PySide6.QtGui import (
    QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QBrush, QCursor,
)
from PySide6.QtWidgets import QWidget

from annotator.core.project import class_color
from annotator.core.shapes import Box, MIN_SIDE, SOURCE_MANUAL
from annotator.ui.theme import CANVAS_BG, FAINT, INK, LINE_STRONG, mono_font

# Handle layout: 4 corners then 4 edge midpoints.
H_TL, H_TC, H_TR, H_RC, H_BR, H_BC, H_BL, H_LC = range(8)

HANDLE_PX = 8          # on-screen handle size (screen pixels, zoom-independent)
HANDLE_GRAB_PX = 11    # slightly larger grab radius for comfort
MAX_UNDO = 60

_HANDLE_CURSORS = {
    H_TL: Qt.CursorShape.SizeFDiagCursor,
    H_BR: Qt.CursorShape.SizeFDiagCursor,
    H_TR: Qt.CursorShape.SizeBDiagCursor,
    H_BL: Qt.CursorShape.SizeBDiagCursor,
    H_TC: Qt.CursorShape.SizeVerCursor,
    H_BC: Qt.CursorShape.SizeVerCursor,
    H_LC: Qt.CursorShape.SizeHorCursor,
    H_RC: Qt.CursorShape.SizeHorCursor,
}


class AnnotationCanvas(QWidget):
    """Displays one image and lets the user edit its bounding boxes."""

    MODE_SELECT = "select"
    MODE_DRAW = "draw"

    annotationsChanged = Signal()      # geometry/class/count changed -> autosave
    selectionChanged = Signal(int)     # selected index, or -1
    zoomChanged = Signal(float)
    statusMessage = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(420, 320)

        self._image: QImage | None = None
        self._boxes: list[Box] = []
        self._classes: list[str] = []
        self._active_class = 0
        self._selected = -1
        self._mode = self.MODE_SELECT

        self._scale = 1.0
        self._offset = QPointF(0.0, 0.0)
        self._fitted = False

        # Drag state
        self._drag: str | None = None      # 'new' | 'move' | 'resize' | 'pan'
        self._drag_handle = -1
        self._drag_anchor_img = QPointF()
        self._drag_anchor_widget = QPointF()
        self._drag_origin_box: Box | None = None
        self._drag_offset_start = QPointF()
        self._new_box: Box | None = None
        self._hover_handle = -1
        self._space_held = False

        self._undo: list[tuple[list[Box], int]] = []
        self._chip_rects: list[QRectF] = []

    # ==================================================================
    # Content
    # ==================================================================
    def set_image(self, image: QImage | None, boxes: list[Box] | None = None) -> None:
        """Load a new image (or clear the canvas) and reset the view."""
        self._image = image
        self._boxes = list(boxes or [])
        self._selected = -1
        self._undo.clear()
        self._drag = None
        self._new_box = None
        self._fitted = False
        self.fit_to_view()
        self.selectionChanged.emit(-1)
        self.update()

    def set_boxes(self, boxes: list[Box]) -> None:
        """Replace boxes without touching the view transform."""
        self._boxes = list(boxes)
        self._selected = -1
        self._undo.clear()
        self.selectionChanged.emit(-1)
        self.update()

    def boxes(self) -> list[Box]:
        return self._boxes

    def set_classes(self, classes: list[str]) -> None:
        self._classes = list(classes)
        self.update()

    def set_active_class(self, class_id: int) -> None:
        self._active_class = max(0, class_id)

    def active_class(self) -> int:
        return self._active_class

    def has_image(self) -> bool:
        return self._image is not None and not self._image.isNull()

    def image_size(self) -> tuple[int, int]:
        if not self.has_image():
            return (0, 0)
        return (self._image.width(), self._image.height())

    # ==================================================================
    # Mode
    # ==================================================================
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode == self._mode:
            return
        self._mode = mode
        self._drag = None
        self._new_box = None
        self._apply_cursor()
        self.update()

    def toggle_mode(self) -> None:
        self.set_mode(self.MODE_SELECT if self._mode == self.MODE_DRAW else self.MODE_DRAW)

    # ==================================================================
    # Selection
    # ==================================================================
    def selected_index(self) -> int:
        return self._selected

    def select(self, index: int) -> None:
        index = index if 0 <= index < len(self._boxes) else -1
        if index != self._selected:
            self._selected = index
            self.selectionChanged.emit(index)
            self.update()

    def select_next(self, step: int = 1) -> None:
        if not self._boxes:
            return
        if self._selected < 0:
            self.select(0 if step > 0 else len(self._boxes) - 1)
        else:
            self.select((self._selected + step) % len(self._boxes))

    # ==================================================================
    # Mutations (each snapshots for undo, then reports for autosave)
    # ==================================================================
    def _push_undo(self) -> None:
        self._undo.append(([b.copy() for b in self._boxes], self._selected))
        if len(self._undo) > MAX_UNDO:
            self._undo.pop(0)

    def undo(self) -> bool:
        if not self._undo:
            self.statusMessage.emit("Nothing to undo")
            return False
        boxes, sel = self._undo.pop()
        self._boxes = boxes
        self._selected = sel if 0 <= sel < len(boxes) else -1
        self.selectionChanged.emit(self._selected)
        self.annotationsChanged.emit()
        self.update()
        return True

    def delete_selected(self) -> bool:
        if not 0 <= self._selected < len(self._boxes):
            self.statusMessage.emit("No box selected")
            return False
        self._push_undo()
        self._boxes.pop(self._selected)
        self._selected = min(self._selected, len(self._boxes) - 1)
        self.selectionChanged.emit(self._selected)
        self.annotationsChanged.emit()
        self.update()
        return True

    def delete_all(self) -> bool:
        if not self._boxes:
            return False
        self._push_undo()
        self._boxes.clear()
        self._selected = -1
        self.selectionChanged.emit(-1)
        self.annotationsChanged.emit()
        self.update()
        return True

    def set_selected_class(self, class_id: int) -> bool:
        if not 0 <= self._selected < len(self._boxes):
            return False
        if self._boxes[self._selected].class_id == class_id:
            return False
        self._push_undo()
        box = self._boxes[self._selected]
        box.class_id = class_id
        box.source = SOURCE_MANUAL   # a human confirmed this label
        box.score = None
        self.annotationsChanged.emit()
        self.update()
        return True

    def remap_classes(self, deleted_index: int) -> None:
        """Mirror a class deletion onto the in-memory boxes."""
        kept: list[Box] = []
        for b in self._boxes:
            if b.class_id == deleted_index:
                continue
            if b.class_id > deleted_index:
                b.class_id -= 1
            kept.append(b)
        self._boxes = kept
        self._selected = -1
        self._undo.clear()
        self.selectionChanged.emit(-1)
        self.update()

    def nudge_selected(self, dx: float, dy: float) -> None:
        """Arrow-key nudge of the selected box, in image pixels."""
        if not 0 <= self._selected < len(self._boxes):
            return
        iw, ih = self.image_size()
        b = self._boxes[self._selected]
        dx = max(-b.x1, min(dx, iw - b.x2))
        dy = max(-b.y1, min(dy, ih - b.y2))
        if dx == 0 and dy == 0:
            return
        self._push_undo()
        b.x1 += dx; b.x2 += dx
        b.y1 += dy; b.y2 += dy
        self.annotationsChanged.emit()
        self.update()

    # ==================================================================
    # View transform
    # ==================================================================
    def fit_to_view(self) -> None:
        if not self.has_image():
            self._scale = 1.0
            self._offset = QPointF(0.0, 0.0)
            self.zoomChanged.emit(1.0)
            self.update()
            return
        iw, ih = self.image_size()
        pad = 24.0
        avail_w = max(50.0, self.width() - pad * 2)
        avail_h = max(50.0, self.height() - pad * 2)
        self._scale = min(avail_w / iw, avail_h / ih)
        self._center_image()
        self._fitted = True
        self.zoomChanged.emit(self._scale)
        self.update()

    def _center_image(self) -> None:
        iw, ih = self.image_size()
        self._offset = QPointF(
            (self.width() - iw * self._scale) / 2.0,
            (self.height() - ih * self._scale) / 2.0,
        )

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        """Scale about *anchor* (widget coords), keeping that point fixed."""
        if not self.has_image():
            return
        new_scale = max(0.05, min(40.0, self._scale * factor))
        if new_scale == self._scale:
            return
        if anchor is None:
            anchor = QPointF(self.width() / 2.0, self.height() / 2.0)
        img_pt = self._to_image(anchor)
        self._scale = new_scale
        # Re-derive the offset so img_pt lands back under the anchor.
        self._offset = QPointF(
            anchor.x() - img_pt.x() * self._scale,
            anchor.y() - img_pt.y() * self._scale,
        )
        self._fitted = False
        self.zoomChanged.emit(self._scale)
        self.update()

    def zoom_level(self) -> float:
        return self._scale

    def _to_image(self, p: QPointF) -> QPointF:
        return QPointF(
            (p.x() - self._offset.x()) / self._scale,
            (p.y() - self._offset.y()) / self._scale,
        )

    def _to_widget(self, p: QPointF) -> QPointF:
        return QPointF(
            p.x() * self._scale + self._offset.x(),
            p.y() * self._scale + self._offset.y(),
        )

    def _box_rect_widget(self, box: Box) -> QRectF:
        b = box.normalised()
        tl = self._to_widget(QPointF(b.x1, b.y1))
        br = self._to_widget(QPointF(b.x2, b.y2))
        return QRectF(tl, br)

    def _handle_points(self, box: Box) -> list[QPointF]:
        r = self._box_rect_widget(box)
        cx, cy = r.center().x(), r.center().y()
        return [
            QPointF(r.left(), r.top()),      # H_TL
            QPointF(cx, r.top()),            # H_TC
            QPointF(r.right(), r.top()),     # H_TR
            QPointF(r.right(), cy),          # H_RC
            QPointF(r.right(), r.bottom()),  # H_BR
            QPointF(cx, r.bottom()),         # H_BC
            QPointF(r.left(), r.bottom()),   # H_BL
            QPointF(r.left(), cy),           # H_LC
        ]

    def _handle_at(self, pos: QPointF, box: Box) -> int:
        half = HANDLE_GRAB_PX / 2.0
        for i, hp in enumerate(self._handle_points(box)):
            if abs(pos.x() - hp.x()) <= half and abs(pos.y() - hp.y()) <= half:
                return i
        return -1

    def _box_at(self, img_pt: QPointF) -> int:
        """Topmost box under *img_pt*, preferring the current selection."""
        if 0 <= self._selected < len(self._boxes):
            if self._boxes[self._selected].contains(img_pt.x(), img_pt.y()):
                return self._selected
        best, best_area = -1, None
        for i in range(len(self._boxes) - 1, -1, -1):
            b = self._boxes[i]
            if b.contains(img_pt.x(), img_pt.y()):
                # Smallest hit wins, so a box nested inside another stays reachable.
                if best_area is None or b.area < best_area:
                    best, best_area = i, b.area
        return best

    # ==================================================================
    # Events
    # ==================================================================
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fitted or not self.has_image():
            self.fit_to_view()

    def wheelEvent(self, event):
        if not self.has_image():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        self.zoom_by(1.15 if delta > 0 else 1 / 1.15, QPointF(event.position()))
        event.accept()

    def mousePressEvent(self, event):
        if not self.has_image():
            return
        pos = QPointF(event.position())
        img_pt = self._to_image(pos)
        button = event.button()

        # Pan: middle button, or Space held with the left button.
        if button == Qt.MouseButton.MiddleButton or (
            button == Qt.MouseButton.LeftButton and self._space_held
        ):
            self._drag = "pan"
            self._drag_anchor_widget = pos
            self._drag_offset_start = QPointF(self._offset)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if button == Qt.MouseButton.RightButton:
            # Right-click selects whatever is under the cursor (menu is wired
            # up by the main window).
            self.select(self._box_at(img_pt))
            return

        if button != Qt.MouseButton.LeftButton:
            return

        if self._mode == self.MODE_DRAW:
            self._drag = "new"
            self._drag_anchor_img = img_pt
            self._new_box = Box(
                x1=img_pt.x(), y1=img_pt.y(), x2=img_pt.x(), y2=img_pt.y(),
                class_id=self._active_class,
            )
            self.update()
            return

        # --- select mode ---
        if 0 <= self._selected < len(self._boxes):
            handle = self._handle_at(pos, self._boxes[self._selected])
            if handle >= 0:
                self._drag = "resize"
                self._drag_handle = handle
                self._drag_origin_box = self._boxes[self._selected].copy()
                self._push_undo()
                return

        hit = self._box_at(img_pt)
        self.select(hit)
        if hit >= 0:
            self._drag = "move"
            self._drag_anchor_img = img_pt
            self._drag_origin_box = self._boxes[hit].copy()
            self._push_undo()
            self.setCursor(Qt.CursorShape.SizeAllCursor)

    def mouseMoveEvent(self, event):
        if not self.has_image():
            return
        pos = QPointF(event.position())
        img_pt = self._to_image(pos)
        iw, ih = self.image_size()

        if self._drag == "pan":
            delta = pos - self._drag_anchor_widget
            self._offset = self._drag_offset_start + delta
            self._fitted = False
            self.update()
            return

        if self._drag == "new" and self._new_box is not None:
            self._new_box.x2 = max(0.0, min(img_pt.x(), float(iw)))
            self._new_box.y2 = max(0.0, min(img_pt.y(), float(ih)))
            self.update()
            return

        if self._drag == "move" and self._drag_origin_box is not None:
            dx = img_pt.x() - self._drag_anchor_img.x()
            dy = img_pt.y() - self._drag_anchor_img.y()
            o = self._drag_origin_box.normalised()
            # Clamp the delta so the box slides along the edge instead of
            # deforming when it reaches the image border.
            dx = max(-o.x1, min(dx, iw - o.x2))
            dy = max(-o.y1, min(dy, ih - o.y2))
            b = self._boxes[self._selected]
            b.x1, b.y1 = o.x1 + dx, o.y1 + dy
            b.x2, b.y2 = o.x2 + dx, o.y2 + dy
            self.update()
            return

        if self._drag == "resize" and self._drag_origin_box is not None:
            self._apply_resize(img_pt, iw, ih)
            self.update()
            return

        # Idle: hover feedback.
        prev = self._hover_handle
        self._hover_handle = -1
        if self._mode == self.MODE_SELECT and 0 <= self._selected < len(self._boxes):
            self._hover_handle = self._handle_at(pos, self._boxes[self._selected])
        if self._hover_handle != prev:
            self._apply_cursor()
        elif self._mode == self.MODE_SELECT:
            self._apply_cursor(img_pt)
        if self._mode == self.MODE_DRAW:
            self.update()  # keep the crosshair following the cursor

    def _apply_resize(self, img_pt: QPointF, iw: int, ih: int) -> None:
        o = self._drag_origin_box.normalised()
        x = max(0.0, min(img_pt.x(), float(iw)))
        y = max(0.0, min(img_pt.y(), float(ih)))
        x1, y1, x2, y2 = o.x1, o.y1, o.x2, o.y2
        h = self._drag_handle

        if h in (H_TL, H_LC, H_BL):
            x1 = x
        if h in (H_TR, H_RC, H_BR):
            x2 = x
        if h in (H_TL, H_TC, H_TR):
            y1 = y
        if h in (H_BL, H_BC, H_BR):
            y2 = y

        b = self._boxes[self._selected]
        # Normalise so dragging a handle past the opposite edge simply flips
        # the box rather than inverting it.
        b.x1, b.y1, b.x2, b.y2 = min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
        if b.width < MIN_SIDE:
            b.x2 = b.x1 + MIN_SIDE
        if b.height < MIN_SIDE:
            b.y2 = b.y1 + MIN_SIDE

    def mouseReleaseEvent(self, event):
        drag, self._drag = self._drag, None

        if drag == "new" and self._new_box is not None:
            iw, ih = self.image_size()
            box = self._new_box.clamped(iw, ih)
            self._new_box = None
            if box.is_valid():
                self._push_undo()
                self._boxes.append(box)
                self._selected = len(self._boxes) - 1
                self.selectionChanged.emit(self._selected)
                self.annotationsChanged.emit()
                name = (
                    self._classes[box.class_id]
                    if 0 <= box.class_id < len(self._classes)
                    else str(box.class_id)
                )
                self.statusMessage.emit(f"Added '{name}' box")
            else:
                self.statusMessage.emit("Box too small - discarded")

        elif drag in ("move", "resize"):
            iw, ih = self.image_size()
            if 0 <= self._selected < len(self._boxes):
                self._boxes[self._selected] = self._boxes[self._selected].clamped(iw, ih)
            self.annotationsChanged.emit()

        self._drag_origin_box = None
        self._drag_handle = -1
        self._apply_cursor()
        self.update()

    def mouseDoubleClickEvent(self, event):
        # Double-click empty space to fit; on a box, zoom to it.
        if not self.has_image():
            return
        img_pt = self._to_image(QPointF(event.position()))
        if self._box_at(img_pt) < 0:
            self.fit_to_view()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            self._apply_cursor()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def leaveEvent(self, event):
        self._hover_handle = -1
        super().leaveEvent(event)

    def _apply_cursor(self, img_pt: QPointF | None = None) -> None:
        if self._space_held:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            return
        if self._mode == self.MODE_DRAW:
            self.setCursor(Qt.CursorShape.CrossCursor)
            return
        if self._hover_handle >= 0:
            self.setCursor(_HANDLE_CURSORS.get(self._hover_handle, Qt.CursorShape.ArrowCursor))
            return
        if img_pt is not None and self._box_at(img_pt) >= 0:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            return
        self.setCursor(Qt.CursorShape.ArrowCursor)

    # ==================================================================
    # Painting
    # ==================================================================
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(CANVAS_BG))

        if not self.has_image():
            self._paint_empty(painter)
            painter.end()
            return

        iw, ih = self.image_size()
        target = QRectF(
            self._offset.x(), self._offset.y(), iw * self._scale, ih * self._scale
        )

        # Only smooth when minifying; at high zoom show crisp pixels so the
        # user can place edges precisely.
        painter.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform, self._scale < 1.0
        )
        painter.drawImage(target, self._image, QRectF(0, 0, iw, ih))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)

        # Image border
        painter.setPen(QPen(QColor(LINE_STRONG), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(target)

        # Chip placement is collision-aware within a single paint pass.
        self._chip_rects = []
        for i, box in enumerate(self._boxes):
            self._paint_box(painter, box, i == self._selected)

        if self._new_box is not None:
            self._paint_pending(painter, self._new_box)

        if self._mode == self.MODE_DRAW and self._drag != "new":
            self._paint_crosshair(painter)

        painter.end()

    def _paint_empty(self, painter: QPainter) -> None:
        painter.setPen(QColor(FAINT))
        f = QFont()
        f.setPointSize(13)
        painter.setFont(f)
        painter.drawText(
            self.rect(),
            Qt.AlignmentFlag.AlignCenter,
            "No image selected\n\nOpen a project and add images to begin",
        )

    def _paint_box(self, painter: QPainter, box: Box, selected: bool) -> None:
        rect = self._box_rect_widget(box)
        color = QColor(class_color(box.class_id))

        if selected:
            fill = QColor(color)
            fill.setAlpha(38)
            painter.setBrush(QBrush(fill))
            pen = QPen(color, 2.4)
        else:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            pen = QPen(color, 1.8)
            if box.source != SOURCE_MANUAL:
                # Model-suggested boxes read as provisional until confirmed.
                pen.setStyle(Qt.PenStyle.DashLine)
                pen.setDashPattern([5, 3])
        painter.setPen(pen)
        painter.drawRect(rect)

        self._paint_label(painter, box, rect, color, selected)

        if selected:
            painter.setBrush(QBrush(QColor("#FFFFFF")))
            painter.setPen(QPen(color, 1.6))
            half = HANDLE_PX / 2.0
            for hp in self._handle_points(box):
                painter.drawRect(QRectF(hp.x() - half, hp.y() - half, HANDLE_PX, HANDLE_PX))

    def _paint_label(
        self, painter: QPainter, box: Box, rect: QRectF, color: QColor, selected: bool
    ) -> None:
        name = (
            self._classes[box.class_id]
            if 0 <= box.class_id < len(self._classes)
            else f"class {box.class_id}"
        )
        text = name if box.score is None else f"{name} {box.score:.2f}"

        f = mono_font(9, bold=True)
        painter.setFont(f)
        fm = QFontMetrics(f)
        tw = fm.horizontalAdvance(text) + 10
        th = fm.height() + 4

        # Sit the chip above the box, flipping inside when there is no room.
        top = rect.top() - th - 2
        if top < 2:
            top = min(rect.top() + 2, self.height() - th - 2)
        left = min(max(rect.left(), 2.0), max(2.0, self.width() - tw - 2))

        chip = QRectF(left, top, tw, th)
        # Dense pothole images put boxes side by side; slide a colliding chip
        # down in whole-row steps so no label is painted over another.
        for _ in range(6):
            if not any(chip.intersects(r) for r in self._chip_rects):
                break
            chip.moveTop(chip.top() + th + 2)
        self._chip_rects.append(QRectF(chip))

        bg = QColor(color)
        bg.setAlpha(255 if selected else 215)
        painter.setBrush(QBrush(bg))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(chip, 3, 3)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(chip, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_pending(self, painter: QPainter, box: Box) -> None:
        rect = self._box_rect_widget(box)
        color = QColor(class_color(box.class_id))
        fill = QColor(color)
        fill.setAlpha(30)
        painter.setBrush(QBrush(fill))
        pen = QPen(color, 2)
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawRect(rect)

        # Live pixel dimensions while dragging.
        b = box.normalised()
        painter.setFont(mono_font(9))
        painter.setPen(QColor(INK))
        painter.drawText(
            QPointF(rect.left(), rect.bottom() + 14),
            f"{int(b.width)} x {int(b.height)} px",
        )

    def _paint_crosshair(self, painter: QPainter) -> None:
        pos = self.mapFromGlobal(QCursor.pos())
        if not self.rect().contains(pos):
            return
        pen = QPen(QColor(90, 103, 121, 110), 1)
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawLine(0, pos.y(), self.width(), pos.y())
        painter.drawLine(pos.x(), 0, pos.x(), self.height())
