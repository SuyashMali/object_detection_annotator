"""
annotator/ui/panels.py
Side panels: image roster (left), class manager and annotation list (right).

Each panel is self-contained and communicates upward via signals only, so the
main window stays the single place where project state is mutated.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap, QPainter
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QListWidget,
    QListWidgetItem, QLineEdit, QInputDialog, QFrame, QComboBox,
    QAbstractItemView, QCheckBox,
)

from annotator.core.project import class_color
from annotator.core.shapes import SOURCE_AUTO
from annotator.ui.theme import FAINT, AMBER_INK, INK


def _panel_title(text: str) -> QLabel:
    lbl = QLabel(text.upper())
    lbl.setObjectName("PanelTitle")
    return lbl


def swatch_icon(color: str, size: int = 11) -> QIcon:
    """Small rounded colour chip used to key list rows to a class."""
    pm = QPixmap(size + 4, size + 4)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setBrush(QColor(color))
    p.setPen(QColor(0, 0, 0, 40))
    p.drawRoundedRect(2, 2, size, size, 3, 3)
    p.end()
    return QIcon(pm)


# ======================================================================
# Image roster
# ======================================================================
class ImageListPanel(QWidget):
    """Dataset image list with multi-select add/delete and a name filter."""

    imageSelected = Signal(str)          # user activated an image
    addImagesRequested = Signal()
    deleteImagesRequested = Signal(list)  # list[str] of image names
    autoLabelRequested = Signal(list)     # re-run the model on these names

    def __init__(self, parent=None):
        super().__init__(parent)
        self._names: list[str] = []
        self._counts: dict[str, int] = {}
        self._suppress = False
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        panel = QFrame()
        panel.setObjectName("Panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(_panel_title("Images"))
        head.addStretch(1)
        self.count_label = QLabel("0")
        self.count_label.setObjectName("StatValue")
        head.addWidget(self.count_label)
        lay.addLayout(head)

        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter by name...")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(self._refresh_view)
        lay.addWidget(self.filter_edit)

        self.unlabelled_only = QCheckBox("Unlabelled only")
        self.unlabelled_only.toggled.connect(self._refresh_view)
        lay.addWidget(self.unlabelled_only)

        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setUniformItemSizes(True)
        self.list.currentItemChanged.connect(self._on_current_changed)
        self.list.itemClicked.connect(self._on_item_clicked)
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._on_context_menu)
        lay.addWidget(self.list, 1)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.btn_add = QPushButton("+  Add Images")
        self.btn_add.setObjectName("Primary")
        self.btn_add.setToolTip("Add one or many images to this dataset  (Ctrl+O)")
        self.btn_add.clicked.connect(self.addImagesRequested.emit)
        btns.addWidget(self.btn_add, 1)

        self.btn_delete = QPushButton("Delete")
        self.btn_delete.setObjectName("Danger")
        self.btn_delete.setToolTip(
            "Delete every selected image and its labels\n"
            "Shift-click or Cmd/Ctrl-click to select several"
        )
        self.btn_delete.clicked.connect(self._emit_delete)
        btns.addWidget(self.btn_delete)
        lay.addLayout(btns)

        hint = QLabel("Shift / Cmd-click selects multiple")
        hint.setObjectName("Hint")
        lay.addWidget(hint)

        root.addWidget(panel, 1)

    # ------------------------------------------------------------------
    def set_images(self, names: list[str], counts: dict[str, int]) -> None:
        self._names = list(names)
        self._counts = dict(counts)
        self._refresh_view()

    def update_count(self, name: str, count: int) -> None:
        """Refresh one row's badge without rebuilding the list."""
        self._counts[name] = count
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == name:
                self._style_item(item, name, count)
                break

    def _passes_filter(self, name: str) -> bool:
        needle = self.filter_edit.text().strip().lower()
        if needle and needle not in name.lower():
            return False
        if self.unlabelled_only.isChecked() and self._counts.get(name, -1) > 0:
            return False
        return True

    def _refresh_view(self) -> None:
        current = self.current_name()
        self._suppress = True
        self.list.clear()
        for name in self._names:
            if not self._passes_filter(name):
                continue
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, name)
            self._style_item(item, name, self._counts.get(name, -1))
            self.list.addItem(item)
        self._suppress = False

        self.count_label.setText(str(len(self._names)))
        if current:
            self.select_name(current, emit=False)

    def _style_item(self, item: QListWidgetItem, name: str, count: int) -> None:
        if count < 0:
            item.setText(f"{name}")
            item.setForeground(QColor(FAINT))
            item.setToolTip(f"{name}\nNot yet annotated")
        elif count == 0:
            item.setText(f"{name}    0")
            item.setForeground(QColor(AMBER_INK))
            item.setToolTip(f"{name}\nSaved with no boxes (negative sample)")
        else:
            item.setText(f"{name}    {count}")
            item.setForeground(QColor(INK))
            item.setToolTip(f"{name}\n{count} box(es)")

    # ------------------------------------------------------------------
    def current_name(self) -> str | None:
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def selected_names(self) -> list[str]:
        return [i.data(Qt.ItemDataRole.UserRole) for i in self.list.selectedItems()]

    def visible_names(self) -> list[str]:
        return [
            self.list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.list.count())
        ]

    def select_name(self, name: str, emit: bool = True) -> bool:
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == name:
                if not emit:
                    self._suppress = True
                self.list.setCurrentItem(item)
                self.list.scrollToItem(item, QAbstractItemView.ScrollHint.EnsureVisible)
                self._suppress = False
                return True
        return False

    def step(self, delta: int) -> str | None:
        """Move the cursor by *delta* rows within the visible list."""
        n = self.list.count()
        if n == 0:
            return None
        row = self.list.currentRow()
        row = 0 if row < 0 else max(0, min(n - 1, row + delta))
        self.list.setCurrentRow(row)
        return self.current_name()

    def _on_current_changed(self, current, _previous) -> None:
        if self._suppress or current is None:
            return
        self.imageSelected.emit(current.data(Qt.ItemDataRole.UserRole))

    def _on_item_clicked(self, item) -> None:
        # Re-emit on click so re-selecting the current row still loads it.
        if not self._suppress and item is not None:
            self.imageSelected.emit(item.data(Qt.ItemDataRole.UserRole))

    def _emit_delete(self) -> None:
        names = self.selected_names()
        if names:
            self.deleteImagesRequested.emit(names)

    def _on_context_menu(self, pos) -> None:
        from PySide6.QtWidgets import QMenu

        names = self.selected_names()
        if not names:
            return
        menu = QMenu(self)
        act_auto = menu.addAction(f"Re-run auto-label on {len(names)} image(s)")
        menu.addSeparator()
        act_del = menu.addAction(f"Delete {len(names)} image(s)")
        chosen = menu.exec(self.list.mapToGlobal(pos))
        if chosen == act_del:
            self.deleteImagesRequested.emit(names)
        elif chosen == act_auto:
            self.autoLabelRequested.emit(names)


# ======================================================================
# Class manager
# ======================================================================
class ClassPanel(QWidget):
    """Class list with add / rename / delete and the active drawing class."""

    activeClassChanged = Signal(int)
    addClassRequested = Signal(str)
    renameClassRequested = Signal(int, str)
    deleteClassRequested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._classes: list[str] = []
        self._suppress = False
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        panel = QFrame()
        panel.setObjectName("Panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        head = QHBoxLayout()
        head.addWidget(_panel_title("Classes"))
        head.addStretch(1)
        hint = QLabel("1-9 sets active")
        hint.setObjectName("Hint")
        head.addWidget(hint)
        lay.addLayout(head)

        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._on_row_changed)
        lay.addWidget(self.list)

        btns = QHBoxLayout()
        btns.setSpacing(6)
        self.btn_add = QPushButton("+ Add")
        self.btn_add.setObjectName("Ghost")
        self.btn_add.setToolTip("Add a new class to the dataset")
        self.btn_add.clicked.connect(self._on_add)
        btns.addWidget(self.btn_add)

        self.btn_rename = QPushButton("Rename")
        self.btn_rename.setObjectName("Ghost")
        self.btn_rename.clicked.connect(self._on_rename)
        btns.addWidget(self.btn_rename)

        self.btn_delete = QPushButton("Delete")
        self.btn_delete.setObjectName("Danger")
        self.btn_delete.setToolTip("Delete this class and every box using it")
        self.btn_delete.clicked.connect(self._on_delete)
        btns.addWidget(self.btn_delete)
        lay.addLayout(btns)

        root.addWidget(panel)

    # ------------------------------------------------------------------
    def set_classes(self, classes: list[str], active: int = 0) -> None:
        self._classes = list(classes)
        self._suppress = True
        self.list.clear()
        for i, name in enumerate(self._classes):
            item = QListWidgetItem(swatch_icon(class_color(i)), f"{name}")
            item.setToolTip(f"Class index {i} - press {i + 1} to make active")
            self.list.addItem(item)
        if self._classes:
            self.list.setCurrentRow(max(0, min(active, len(self._classes) - 1)))
        self._suppress = False
        self._fit_height()
        self._update_buttons()

    def _fit_height(self) -> None:
        """Size the list to its contents so a short class list stays compact
        and a long one scrolls instead of squeezing the panels below it."""
        rows = max(1, self.list.count())
        row_h = self.list.sizeHintForRow(0) if self.list.count() else 30
        row_h = row_h if row_h > 0 else 30
        height = min(196, rows * row_h + 10)
        self.list.setMaximumHeight(height)
        # Soft floor: a hard minimum that cannot be satisfied makes Qt
        # overflow the panel frame instead of scrolling the list.
        self.list.setMinimumHeight(min(height, 66))

    def active_class(self) -> int:
        return max(0, self.list.currentRow())

    def set_active_class(self, index: int) -> None:
        if 0 <= index < self.list.count():
            self.list.setCurrentRow(index)

    def _update_buttons(self) -> None:
        has = self.list.count() > 0
        self.btn_rename.setEnabled(has)
        # A dataset must retain at least one class.
        self.btn_delete.setEnabled(self.list.count() > 1)

    def _on_row_changed(self, row: int) -> None:
        self._update_buttons()
        if not self._suppress and row >= 0:
            self.activeClassChanged.emit(row)

    def _on_add(self) -> None:
        name, ok = QInputDialog.getText(self, "Add Class", "New class name:")
        if ok and name.strip():
            self.addClassRequested.emit(name.strip())

    def _on_rename(self) -> None:
        row = self.list.currentRow()
        if row < 0:
            return
        name, ok = QInputDialog.getText(
            self, "Rename Class", "Class name:", text=self._classes[row]
        )
        if ok and name.strip():
            self.renameClassRequested.emit(row, name.strip())

    def _on_delete(self) -> None:
        row = self.list.currentRow()
        if row < 0:
            return
        self.deleteClassRequested.emit(row)


# ======================================================================
# Annotation list for the current image
# ======================================================================
class AnnotationListPanel(QWidget):
    """Boxes on the current image, with class reassignment and delete."""

    boxSelected = Signal(int)
    boxDeleteRequested = Signal(int)
    boxClassChangeRequested = Signal(int, int)  # box index, new class id
    clearAllRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._suppress = False
        self._classes: list[str] = []
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        panel = QFrame()
        panel.setObjectName("Panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        head = QHBoxLayout()
        head.addWidget(_panel_title("Annotations"))
        head.addStretch(1)
        self.count_label = QLabel("0")
        self.count_label.setObjectName("StatValue")
        head.addWidget(self.count_label)
        lay.addLayout(head)

        self.list = QListWidget()
        self.list.setMinimumHeight(96)
        self.list.currentRowChanged.connect(self._on_row_changed)
        lay.addWidget(self.list, 1)

        row = QHBoxLayout()
        row.setSpacing(6)
        lbl = QLabel("Class")
        lbl.setObjectName("ToolLabel")
        row.addWidget(lbl)
        self.class_combo = QComboBox()
        self.class_combo.setToolTip("Change the class of the selected box")
        self.class_combo.activated.connect(self._on_class_activated)
        row.addWidget(self.class_combo, 1)
        lay.addLayout(row)

        btns = QHBoxLayout()
        btns.setSpacing(6)
        self.btn_delete = QPushButton("Delete Box")
        self.btn_delete.setObjectName("Danger")
        self.btn_delete.setToolTip("Delete the selected box  (Del)")
        self.btn_delete.clicked.connect(self._on_delete)
        btns.addWidget(self.btn_delete, 1)

        self.btn_clear = QPushButton("Clear All")
        self.btn_clear.setObjectName("Ghost")
        self.btn_clear.setToolTip("Remove every box on this image")
        self.btn_clear.clicked.connect(self.clearAllRequested.emit)
        btns.addWidget(self.btn_clear)
        lay.addLayout(btns)

        root.addWidget(panel, 1)

    # ------------------------------------------------------------------
    def set_classes(self, classes: list[str]) -> None:
        self._classes = list(classes)
        self._suppress = True
        self.class_combo.clear()
        for i, name in enumerate(self._classes):
            self.class_combo.addItem(swatch_icon(class_color(i)), name)
        self._suppress = False

    def set_boxes(self, boxes: list, selected: int = -1) -> None:
        self._suppress = True
        self.list.clear()
        for i, b in enumerate(boxes):
            name = (
                self._classes[b.class_id]
                if 0 <= b.class_id < len(self._classes)
                else f"class {b.class_id}"
            )
            bn = b.normalised()
            detail = f"{int(bn.width)}x{int(bn.height)}"
            if b.source == SOURCE_AUTO and b.score is not None:
                detail += f"   model {b.score:.2f}"
            item = QListWidgetItem(swatch_icon(class_color(b.class_id)), f"{name}    {detail}")
            item.setToolTip(
                f"{name}\n"
                f"x1,y1 = {int(bn.x1)}, {int(bn.y1)}\n"
                f"x2,y2 = {int(bn.x2)}, {int(bn.y2)}\n"
                f"source = {b.source}"
            )
            self.list.addItem(item)
        if 0 <= selected < self.list.count():
            self.list.setCurrentRow(selected)
        else:
            self.list.setCurrentRow(-1)
        self._suppress = False

        self.count_label.setText(str(len(boxes)))
        self._sync_enabled(boxes, selected)

    def set_selected(self, index: int) -> None:
        self._suppress = True
        if 0 <= index < self.list.count():
            self.list.setCurrentRow(index)
        else:
            self.list.clearSelection()
            self.list.setCurrentRow(-1)
        self._suppress = False
        self._sync_enabled(range(self.list.count()), index)

    def _sync_enabled(self, boxes, selected: int) -> None:
        has_sel = 0 <= selected < self.list.count()
        self.btn_delete.setEnabled(has_sel)
        self.class_combo.setEnabled(has_sel)
        self.btn_clear.setEnabled(self.list.count() > 0)

    def _on_row_changed(self, row: int) -> None:
        if self._suppress:
            return
        self._sync_enabled(None, row)
        if row >= 0:
            self.boxSelected.emit(row)

    def _on_class_activated(self, class_index: int) -> None:
        if self._suppress:
            return
        row = self.list.currentRow()
        if row >= 0 and class_index >= 0:
            self.boxClassChangeRequested.emit(row, class_index)

    def _on_delete(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            self.boxDeleteRequested.emit(row)

    def sync_combo_to_box(self, class_id: int) -> None:
        self._suppress = True
        if 0 <= class_id < self.class_combo.count():
            self.class_combo.setCurrentIndex(class_id)
        self._suppress = False
