"""
annotator/ui/main_window.py
Main window: project selection, image roster, annotation canvas, class manager,
auto-labelling and autosave.

Every annotation edit is written straight to the project's YOLO26 label file --
there is no explicit save step and no unsaved state to lose.
"""
from __future__ import annotations

import os
import sys
import time

import cv2
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QSplitter, QFileDialog, QMessageBox, QComboBox, QDoubleSpinBox,
    QProgressBar, QApplication, QLineEdit, QAbstractSpinBox,
    QButtonGroup, QScrollArea, QDialog, QProgressDialog,
)

from annotator.core.detector import find_models, model_class_names

from annotator.core.autolabel import AutoLabelWorker, read_image_bgr
from annotator.core.project import Project, ProjectError, IMAGE_EXTS
from annotator.core.runtime import detect_accelerator
from annotator.core.survey import (
    REMOVED_DIR, convert_session, is_survey_session, plan_conversion, scan_session,
)
from annotator.ui.survey_dialog import SurveyConvertDialog
from annotator.ui.canvas import AnnotationCanvas
from annotator.ui.panels import ImageListPanel, ClassPanel, AnnotationListPanel
from annotator.ui.theme import STYLESHEET, MUTED, LINE, MONO

_CMD = "⌘" if sys.platform == "darwin" else "Ctrl+"

SHORTCUT_HELP = [
    ("D", "Draw box"),
    ("V / Esc", "Select mode"),
    ("N  ·  P", "Next / prev image"),
    ("Tab", "Cycle boxes"),
    ("1 - 9", "Set class"),
    ("Del  ·  ⇧Del", "Delete box · clear image"),
    (f"{_CMD}Z  ·  A  ·  F", "Undo · auto-label · fit"),
]


def _vsep() -> QFrame:
    f = QFrame()
    f.setObjectName("VSep")
    f.setFrameShape(QFrame.Shape.VLine)
    f.setFixedWidth(1)
    return f


class ModelCombo(QComboBox):
    """Re-reads the models folder each time it opens, so new files show up."""

    def __init__(self, refresh, parent=None):
        super().__init__(parent)
        self._refresh = refresh

    def showPopup(self) -> None:
        self._refresh()
        super().showPopup()


class MainWindow(QMainWindow):
    def __init__(self, models_dir: str, parent=None):
        super().__init__(parent)
        self.models_dir = models_dir
        self.project: Project | None = None
        self.accel = detect_accelerator()

        self._current_name: str | None = None
        self._img_w = 0
        self._img_h = 0
        self._worker: AutoLabelWorker | None = None
        self._worker_overwrite = False
        self._added_classes: list[str] = []

        self.setWindowTitle("Pothole Survey - Dataset Annotation")
        self.setStyleSheet(STYLESHEET)
        self.resize(1560, 950)
        self.setMinimumSize(1120, 720)

        self._build_ui()
        self._wire()
        self._install_shortcuts()
        self._set_project_enabled(False)
        self._status("Open or create a dataset project to begin.")

    # ==================================================================
    # UI construction
    # ==================================================================
    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())
        root.addWidget(self._build_toolbar())
        root.addWidget(self._build_body(), 1)
        root.addWidget(self._build_status())

        self.setCentralWidget(central)

    # ------------------------------------------------------------------
    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("Header")
        header.setFixedHeight(66)
        lay = QHBoxLayout(header)
        lay.setContentsMargins(22, 12, 22, 12)
        lay.setSpacing(16)

        titles = QVBoxLayout()
        titles.setSpacing(2)
        title = QLabel("Dataset Annotation")
        title.setObjectName("AppTitle")
        titles.addWidget(title)
        self.project_label = QLabel("No project open")
        self.project_label.setObjectName("ProjectPath")
        titles.addWidget(self.project_label)
        lay.addLayout(titles)

        lay.addStretch(1)

        self.accel_chip = QLabel(self.accel.label.upper())
        self.accel_chip.setObjectName("AccelChip" if self.accel.is_gpu else "AccelChipCpu")
        self.accel_chip.setToolTip(
            "Accelerator used for auto-labelling\n"
            f"Providers available: {', '.join(self.accel.available)}"
        )
        lay.addWidget(self.accel_chip)

        self.btn_open = QPushButton("Open Project")
        self.btn_open.setObjectName("Ghost")
        self.btn_open.setToolTip("Open an existing dataset folder  (Ctrl+Shift+O)")
        lay.addWidget(self.btn_open)

        self.btn_new = QPushButton("New Project")
        self.btn_new.setObjectName("Primary")
        self.btn_new.setToolTip("Create a new YOLO26 dataset folder  (Ctrl+N)")
        lay.addWidget(self.btn_new)

        return header

    # ------------------------------------------------------------------
    def _build_toolbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("Toolbar")
        bar.setFixedHeight(58)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(22, 10, 22, 10)
        lay.setSpacing(10)

        # --- edit mode ---
        self.btn_select = QPushButton("Select")
        self.btn_select.setObjectName("Ghost")
        self.btn_select.setCheckable(True)
        self.btn_select.setChecked(True)
        self.btn_select.setToolTip("Select, move and resize boxes  (V)")
        lay.addWidget(self.btn_select)

        self.btn_draw = QPushButton("Draw Box")
        self.btn_draw.setObjectName("Ghost")
        self.btn_draw.setCheckable(True)
        self.btn_draw.setToolTip("Drag on the image to create a box  (D)")
        lay.addWidget(self.btn_draw)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.btn_select)
        self.mode_group.addButton(self.btn_draw)

        lay.addWidget(_vsep())

        # --- navigation ---
        self.btn_prev = QPushButton("‹")
        self.btn_prev.setObjectName("IconBtn")
        self.btn_prev.setToolTip("Previous image  (P)")
        lay.addWidget(self.btn_prev)

        self.nav_label = QLabel("-- / --")
        self.nav_label.setObjectName("StatValue")
        self.nav_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.nav_label.setFixedWidth(84)
        lay.addWidget(self.nav_label)

        self.btn_next = QPushButton("›")
        self.btn_next.setObjectName("IconBtn")
        self.btn_next.setToolTip("Next image  (N)")
        lay.addWidget(self.btn_next)

        lay.addWidget(_vsep())

        # --- zoom ---
        self.btn_zoom_out = QPushButton("−")
        self.btn_zoom_out.setObjectName("IconBtn")
        self.btn_zoom_out.setToolTip("Zoom out")
        lay.addWidget(self.btn_zoom_out)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setObjectName("StatValue")
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setFixedWidth(56)
        lay.addWidget(self.zoom_label)

        self.btn_zoom_in = QPushButton("+")
        self.btn_zoom_in.setObjectName("IconBtn")
        self.btn_zoom_in.setToolTip("Zoom in")
        lay.addWidget(self.btn_zoom_in)

        self.btn_fit = QPushButton("Fit")
        self.btn_fit.setObjectName("IconBtn")
        self.btn_fit.setToolTip("Fit image to view  (F)")
        lay.addWidget(self.btn_fit)

        lay.addStretch(1)

        # --- model / auto-label ---
        model_lbl = QLabel("Model")
        model_lbl.setObjectName("ToolLabel")
        lay.addWidget(model_lbl)

        self.model_combo = ModelCombo(self._refresh_models)
        self.model_combo.setFixedWidth(250)
        self.model_combo.setToolTip(
            "Model used to produce baseline annotations.\n"
            "Lists every .onnx file in the models folder, newest first."
        )
        lay.addWidget(self.model_combo)
        self._refresh_models()

        conf_lbl = QLabel("Conf")
        conf_lbl.setObjectName("ToolLabel")
        lay.addWidget(conf_lbl)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.05, 0.95)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(0.20)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setFixedWidth(74)
        self.conf_spin.setToolTip("Confidence threshold for baseline detections")
        lay.addWidget(self.conf_spin)

        self.btn_autolabel = QPushButton("Auto-label")
        self.btn_autolabel.setObjectName("Ghost")
        self.btn_autolabel.setToolTip(
            "Run the model on images that have no annotations yet.  (A for this image)\n"
            "Multi-class models keep their own classes; a single-class model\n"
            "labels in the active class."
        )
        lay.addWidget(self.btn_autolabel)

        return bar

    # ------------------------------------------------------------------
    def _build_body(self) -> QWidget:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(10)
        splitter.setChildrenCollapsible(False)

        # ---- left: images ----
        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(18, 18, 4, 18)
        self.image_panel = ImageListPanel()
        left_lay.addWidget(self.image_panel)
        splitter.addWidget(left)

        # ---- centre: canvas ----
        centre = QWidget()
        c_lay = QVBoxLayout(centre)
        c_lay.setContentsMargins(14, 18, 14, 18)
        c_lay.setSpacing(10)

        card = QFrame()
        card.setObjectName("Panel")
        card_lay = QVBoxLayout(card)
        card_lay.setContentsMargins(1, 1, 1, 1)
        self.canvas = AnnotationCanvas()
        card_lay.addWidget(self.canvas)
        c_lay.addWidget(card, 1)

        info = QHBoxLayout()
        info.setSpacing(12)
        self.image_info = QLabel("")
        self.image_info.setObjectName("Hint")
        info.addWidget(self.image_info)
        info.addStretch(1)
        self.mode_chip = QLabel("SELECT")
        self.mode_chip.setObjectName("ModeChip")
        info.addWidget(self.mode_chip)
        c_lay.addLayout(info)

        splitter.addWidget(centre)

        # ---- right: classes + annotations + help ----
        right = QWidget()
        r_lay = QVBoxLayout(right)
        r_lay.setContentsMargins(4, 16, 18, 16)
        r_lay.setSpacing(10)

        self.class_panel = ClassPanel()
        r_lay.addWidget(self.class_panel)

        self.annotation_panel = AnnotationListPanel()
        r_lay.addWidget(self.annotation_panel, 1)

        r_lay.addWidget(self._build_help_panel())
        r_lay.addStretch(0)

        right_scroll = QScrollArea()
        right_scroll.setWidget(right)
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setMinimumWidth(300)
        splitter.addWidget(right_scroll)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([270, 900, 320])
        return splitter

    def _build_help_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("Panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)

        title = QLabel("KEYBOARD")
        title.setObjectName("PanelTitle")
        lay.addWidget(title)

        for keys, desc in SHORTCUT_HELP:
            row = QHBoxLayout()
            row.setSpacing(8)
            k = QLabel(keys)
            k.setStyleSheet(
                f"font-family: {MONO}; font-size: 10px;"
                f" color: #3B4757; background-color: #F1F4F8;"
                f" border: 1px solid {LINE}; border-radius: 3px; padding: 2px 5px;"
            )
            k.setMinimumWidth(72)
            k.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.addWidget(k)
            d = QLabel(desc)
            d.setStyleSheet(f"color: {MUTED}; font-size: 11px; background: transparent;")
            row.addWidget(d, 1)
            lay.addLayout(row)

        return panel

    # ------------------------------------------------------------------
    def _build_status(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("StatusBar")
        bar.setFixedHeight(42)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(22, 8, 22, 8)
        lay.setSpacing(14)

        self.status_label = QLabel("")
        self.status_label.setObjectName("StatusText")
        lay.addWidget(self.status_label)

        lay.addStretch(1)

        self.progress = QProgressBar()
        self.progress.setFixedWidth(180)
        self.progress.setVisible(False)
        lay.addWidget(self.progress)

        self.save_chip = QLabel("")
        self.save_chip.setObjectName("SaveChip")
        lay.addWidget(self.save_chip)

        self.stats_label = QLabel("")
        self.stats_label.setObjectName("StatusText")
        lay.addWidget(self.stats_label)

        return bar

    # ==================================================================
    # Wiring
    # ==================================================================
    def _wire(self) -> None:
        self.btn_open.clicked.connect(self.open_project_dialog)
        self.btn_new.clicked.connect(self.new_project_dialog)

        self.btn_select.clicked.connect(lambda: self._set_mode(AnnotationCanvas.MODE_SELECT))
        self.btn_draw.clicked.connect(lambda: self._set_mode(AnnotationCanvas.MODE_DRAW))

        self.btn_prev.clicked.connect(lambda: self._step_image(-1))
        self.btn_next.clicked.connect(lambda: self._step_image(1))

        self.btn_zoom_in.clicked.connect(lambda: self.canvas.zoom_by(1.25))
        self.btn_zoom_out.clicked.connect(lambda: self.canvas.zoom_by(1 / 1.25))
        self.btn_fit.clicked.connect(self.canvas.fit_to_view)
        self.btn_autolabel.clicked.connect(self._autolabel_pending)

        self.canvas.annotationsChanged.connect(self._on_annotations_changed)
        self.canvas.selectionChanged.connect(self._on_canvas_selection)
        self.canvas.zoomChanged.connect(self._on_zoom_changed)
        self.canvas.statusMessage.connect(self._status)

        self.image_panel.imageSelected.connect(self.load_image)
        self.image_panel.addImagesRequested.connect(self.add_images_dialog)
        self.image_panel.deleteImagesRequested.connect(self.delete_images)
        self.image_panel.autoLabelRequested.connect(
            lambda names: self._start_autolabel(names, overwrite=True)
        )

        self.class_panel.activeClassChanged.connect(self._on_active_class_changed)
        self.class_panel.addClassRequested.connect(self.add_class)
        self.class_panel.renameClassRequested.connect(self.rename_class)
        self.class_panel.deleteClassRequested.connect(self.delete_class)

        self.annotation_panel.boxSelected.connect(self.canvas.select)
        self.annotation_panel.boxDeleteRequested.connect(self._delete_box_at)
        self.annotation_panel.boxClassChangeRequested.connect(self._change_box_class)
        self.annotation_panel.clearAllRequested.connect(self._clear_current_image)

    def _install_shortcuts(self) -> None:
        """Ctrl/Cmd combinations only -- single keys are handled in keyPressEvent
        so they never steal typing from the filter box or spin boxes."""
        def add(seq: str, slot):
            sc = QShortcut(QKeySequence(seq), self)
            sc.activated.connect(slot)
            return sc

        add("Ctrl+O", self.add_images_dialog)
        add("Ctrl+Shift+O", self.open_project_dialog)
        add("Ctrl+N", self.new_project_dialog)
        add("Ctrl+Z", self.canvas.undo)
        add("Ctrl+S", self._manual_save)
        add("Ctrl+=", lambda: self.canvas.zoom_by(1.25))
        add("Ctrl++", lambda: self.canvas.zoom_by(1.25))
        add("Ctrl+-", lambda: self.canvas.zoom_by(1 / 1.25))
        add("Ctrl+0", self.canvas.fit_to_view)

    # ==================================================================
    # Project lifecycle
    # ==================================================================
    def open_project_dialog(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open Dataset Project")
        if path:
            self._load_project(path, created=False)

    def new_project_dialog(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "Choose a folder for the new dataset"
        )
        if not path:
            return
        # Creating first would add an empty images/ and hide the session's frames.
        if not is_survey_session(path):
            try:
                Project.create(path)
            except OSError as exc:
                QMessageBox.critical(self, "Could not create project", str(exc))
                return
        self._load_project(path, created=True)

    def _convert_survey_session(self, path: str) -> tuple[bool, str | None]:
        """Offer to turn a survey-vehicle session into a project.

        Returns (carry on opening, status note).
        """
        try:
            session = self._with_progress(
                "Reading survey session...", lambda p: scan_session(path, p)
            )
        except OSError as exc:
            QMessageBox.critical(self, "Could not read survey session", str(exc))
            return False, None

        dialog = SurveyConvertDialog(session, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False, None
        plan = plan_conversion(session, dialog.options())

        try:
            result = self._with_progress(
                "Converting survey session...", lambda p: convert_session(plan, p)
            )
        except OSError as exc:
            QMessageBox.critical(
                self, "Could not convert survey session",
                f"{exc}\n\nNothing was deleted or overwritten; open the folder "
                "again to finish the conversion.",
            )
            return False, None

        note = (
            f"Converted survey session: {result.images} image(s), "
            f"{result.boxes} box(es) on {result.labelled_images} image(s), "
            f"{result.background_images} background."
        )
        if result.moved_images:
            note += f" Moved {result.moved_images} image(s) to {REMOVED_DIR}/."
        if result.kept_existing:
            note += f" Kept {result.kept_existing} existing label file(s)."
        return True, note

    def _with_progress(self, label: str, work):
        """Run *work(progress)* behind a modal progress dialog."""
        dlg = QProgressDialog(label, "", 0, 0, self)
        dlg.setCancelButton(None)  # stopping half-way would only leave work to resume
        dlg.setWindowTitle("Survey session")
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(300)
        dlg.setAutoClose(False)

        def progress(done: int, total: int) -> None:
            dlg.setMaximum(max(total, 1))
            dlg.setValue(done)
            QApplication.processEvents()

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return work(progress)
        finally:
            QApplication.restoreOverrideCursor()
            dlg.close()

    def _load_project(self, path: str, created: bool) -> None:
        self._stop_worker()
        note = None
        if is_survey_session(path):
            proceed, note = self._convert_survey_session(path)
            if not proceed:
                return
        try:
            project = Project.open(path)
        except (ProjectError, OSError) as exc:
            QMessageBox.critical(self, "Could not open project", str(exc))
            return

        self.project = project
        self._current_name = None
        self.canvas.set_image(None)

        self.project_label.setText(project.root)
        self.setWindowTitle(f"Pothole Survey - Annotation - {os.path.basename(project.root)}")
        self._set_project_enabled(True)

        self.class_panel.set_classes(project.classes, active=0)
        self.canvas.set_classes(project.classes)
        self.annotation_panel.set_classes(project.classes)
        self.canvas.set_active_class(0)

        self._refresh_image_list()

        if project.images:
            self.load_image(project.images[0])
            verb = "Created" if created else "Opened"
            self._status(note or f"{verb} project with {len(project.images)} image(s).")
        else:
            self._status(
                "Project ready. Add images to start annotating." if created
                else "No images in this project yet - add some to start."
            )
        self._refresh_stats()

    def _set_project_enabled(self, on: bool) -> None:
        for w in (
            self.btn_select, self.btn_draw, self.btn_prev, self.btn_next,
            self.btn_zoom_in, self.btn_zoom_out, self.btn_fit, self.btn_autolabel,
            self.image_panel, self.class_panel, self.annotation_panel,
            self.model_combo, self.conf_spin,
        ):
            w.setEnabled(on)

    def _refresh_image_list(self) -> None:
        if not self.project:
            return
        counts = {n: self.project.annotation_count(n) for n in self.project.images}
        self.image_panel.set_images(self.project.images, counts)
        if self._current_name:
            self.image_panel.select_name(self._current_name, emit=False)
        self._refresh_nav_label()

    def _refresh_nav_label(self) -> None:
        if not self.project or not self.project.images:
            self.nav_label.setText("-- / --")
            return
        total = len(self.project.images)
        if self._current_name in self.project.images:
            idx = self.project.images.index(self._current_name) + 1
            self.nav_label.setText(f"{idx} / {total}")
        else:
            self.nav_label.setText(f"-- / {total}")

    def _refresh_stats(self) -> None:
        if not self.project:
            self.stats_label.setText("")
            return
        s = self.project.stats()
        parts = [
            f"{s['images']} images",
            f"{s['labelled']} labelled",
            f"{s['boxes']} boxes",
        ]
        self.stats_label.setText("   ·   ".join(parts))

    # ==================================================================
    # Image loading
    # ==================================================================
    def _load_qimage(self, path: str) -> QImage | None:
        img = QImage(path)
        if not img.isNull():
            return img
        # Qt refused it (odd colour profile, unusual encoding) -- try OpenCV.
        arr = read_image_bgr(path)
        if arr is None:
            return None
        h, w = arr.shape[:2]
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()

    def load_image(self, name: str, force: bool = False) -> None:
        if not self.project:
            return
        if name == self._current_name and not force:
            return
        path = self.project.image_path(name)
        img = self._load_qimage(path)
        if img is None:
            self._status(f"Could not read '{name}'.")
            return

        self._current_name = name
        self._img_w, self._img_h = img.width(), img.height()
        boxes = self.project.load_annotations(name, self._img_w, self._img_h)
        self.canvas.set_image(img, boxes)
        self.annotation_panel.set_boxes(boxes, selected=-1)

        note = "" if self.project.annotation_count(name) >= 0 else "  ·  not yet annotated"
        self.image_info.setText(
            f"{name}      {self._img_w} × {self._img_h} px      "
            f"{len(boxes)} box(es){note}"
        )
        self.image_panel.select_name(name, emit=False)
        self._refresh_nav_label()

    def _step_image(self, delta: int) -> None:
        name = self.image_panel.step(delta)
        if name:
            self.load_image(name)

    # ==================================================================
    # Autosave
    # ==================================================================
    def _on_annotations_changed(self) -> None:
        """Any canvas edit lands on disk immediately."""
        if not self.project or not self._current_name:
            return
        boxes = self.canvas.boxes()
        try:
            self.project.save_annotations(
                self._current_name, boxes, self._img_w, self._img_h
            )
        except OSError as exc:
            self.save_chip.setText("SAVE FAILED")
            self.save_chip.setStyleSheet("color: #B3261E; font-weight: 700;")
            QMessageBox.warning(
                self, "Could not save annotations",
                f"Writing labels for '{self._current_name}' failed:\n{exc}",
            )
            return

        self.save_chip.setStyleSheet("")
        self.save_chip.setText(f"SAVED {time.strftime('%H:%M:%S')}")
        self.annotation_panel.set_boxes(boxes, selected=self.canvas.selected_index())
        self.image_panel.update_count(self._current_name, len(boxes))
        self.image_info.setText(
            f"{self._current_name}      {self._img_w} × {self._img_h} px      "
            f"{len(boxes)} box(es)"
        )
        self._refresh_stats()

    def _manual_save(self) -> None:
        if not self.project or not self._current_name:
            return
        self._on_annotations_changed()
        self._status("Annotations saved.")

    # ==================================================================
    # Canvas / panel sync
    # ==================================================================
    def _on_canvas_selection(self, index: int) -> None:
        self.annotation_panel.set_selected(index)
        boxes = self.canvas.boxes()
        if 0 <= index < len(boxes):
            self.annotation_panel.sync_combo_to_box(boxes[index].class_id)

    def _on_zoom_changed(self, scale: float) -> None:
        self.zoom_label.setText(f"{scale * 100:.0f}%")

    def _set_mode(self, mode: str) -> None:
        self.canvas.set_mode(mode)
        is_draw = mode == AnnotationCanvas.MODE_DRAW
        self.btn_draw.setChecked(is_draw)
        self.btn_select.setChecked(not is_draw)
        self.mode_chip.setText("DRAW" if is_draw else "SELECT")
        self.canvas.setFocus()

    def _on_active_class_changed(self, index: int) -> None:
        self.canvas.set_active_class(index)
        name = (
            self.project.classes[index]
            if self.project and 0 <= index < len(self.project.classes)
            else str(index)
        )
        self._status(f"Active class: {name}")

    def _delete_box_at(self, index: int) -> None:
        self.canvas.select(index)
        self.canvas.delete_selected()

    def _change_box_class(self, box_index: int, class_id: int) -> None:
        self.canvas.select(box_index)
        if self.canvas.set_selected_class(class_id):
            name = self.project.classes[class_id] if self.project else str(class_id)
            self._status(f"Box reassigned to '{name}'")

    def _clear_current_image(self) -> None:
        if not self.canvas.boxes():
            return
        reply = QMessageBox.question(
            self, "Clear annotations",
            f"Remove all {len(self.canvas.boxes())} box(es) from this image?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.canvas.delete_all()
            self._status("Image cleared.")

    # ==================================================================
    # Image add / delete
    # ==================================================================
    def add_images_dialog(self) -> None:
        if not self.project:
            return
        patterns = " ".join(f"*{e}" for e in sorted(IMAGE_EXTS))
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add Images to Dataset", "", f"Images ({patterns});;All files (*)"
        )
        if not paths:
            return
        added, skipped = self.project.add_images(paths)
        self._refresh_image_list()
        self._refresh_stats()

        msg = f"Added {len(added)} image(s)."
        if skipped:
            msg += f" {len(skipped)} skipped (unreadable or unsupported)."
        self._status(msg)

        if added and not self._current_name:
            self.load_image(added[0])
        # Baseline pass over just the new files.
        if added:
            self._start_autolabel(added, overwrite=False)

    def delete_images(self, names: list[str]) -> None:
        if not self.project or not names:
            return
        reply = QMessageBox.question(
            self, "Delete images",
            f"Delete {len(names)} image(s) and their annotations from the dataset?\n\n"
            "The image files are removed from the project folder.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        # Pick the next image to show before the roster changes.
        remaining = [n for n in self.project.images if n not in names]
        successor = None
        if self._current_name in names:
            if remaining:
                try:
                    old_idx = self.project.images.index(self._current_name)
                except ValueError:
                    old_idx = 0
                after = [n for n in self.project.images[old_idx + 1:] if n in remaining]
                successor = after[0] if after else remaining[-1]
        else:
            successor = self._current_name

        removed = self.project.delete_images(names)

        if successor is None:
            self._current_name = None
            self.canvas.set_image(None)
            self.annotation_panel.set_boxes([])
            self.image_info.setText("")
        self._refresh_image_list()
        if successor:
            self.load_image(successor, force=True)
        self._refresh_stats()
        self._status(f"Deleted {removed} image(s).")

    # ==================================================================
    # Classes
    # ==================================================================
    def add_class(self, name: str) -> None:
        if not self.project:
            return
        try:
            index = self.project.add_class(name)
        except (ProjectError, OSError) as exc:
            QMessageBox.warning(self, "Could not add class", str(exc))
            return
        self._sync_classes(active=index)
        self._status(f"Added class '{name}' (index {index}).")

    def rename_class(self, index: int, new_name: str) -> None:
        if not self.project:
            return
        try:
            self.project.rename_class(index, new_name)
        except (ProjectError, OSError) as exc:
            QMessageBox.warning(self, "Could not rename class", str(exc))
            return
        self._sync_classes(active=index)
        self._status(f"Class {index} renamed to '{new_name}'.")

    def delete_class(self, index: int) -> None:
        if not self.project:
            return
        name = self.project.classes[index]
        reply = QMessageBox.question(
            self, "Delete class",
            f"Delete class '{name}'?\n\n"
            "Every box using it is removed from the whole dataset, and higher "
            "class indices shift down to stay aligned.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            dropped = self.project.delete_class(index)
        except (ProjectError, OSError) as exc:
            QMessageBox.warning(self, "Could not delete class", str(exc))
            return

        # Mirror the remap onto the loaded image so the canvas matches disk.
        self.canvas.remap_classes(index)
        self._sync_classes(active=0)
        self._refresh_image_list()
        self._refresh_stats()
        self._status(f"Deleted class '{name}' - {dropped} annotation(s) removed.")

    def _sync_classes(self, active: int = 0) -> None:
        if not self.project:
            return
        classes = self.project.classes
        active = max(0, min(active, len(classes) - 1))
        self.class_panel.set_classes(classes, active=active)
        self.canvas.set_classes(classes)
        self.annotation_panel.set_classes(classes)
        self.canvas.set_active_class(active)
        self.annotation_panel.set_boxes(
            self.canvas.boxes(), selected=self.canvas.selected_index()
        )

    # ==================================================================
    # Auto-labelling
    # ==================================================================
    def _autolabel_pending(self) -> None:
        """Toolbar button: label everything that has no annotations yet."""
        if not self.project:
            return
        if self._worker is not None and self._worker.isRunning():
            self._stop_worker()
            self._status("Auto-labelling cancelled.")
            return
        pending = [n for n in self.project.images if self.project.annotation_count(n) <= 0]
        if not pending:
            self._status("Every image already has annotations. Use right-click to re-run.")
            return
        self._start_autolabel(pending, overwrite=False)

    def _autolabel_current(self) -> None:
        if self.project and self._current_name:
            self._start_autolabel([self._current_name], overwrite=True)

    def _refresh_models(self) -> None:
        """List every model file in the models folder, keeping the selection."""
        current = self.model_combo.currentData()
        models = find_models(self.models_dir)
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for name in models:
            path = os.path.join(self.models_dir, name)
            try:
                classes = model_class_names(path)
                tip = f"{name}\nClasses: {', '.join(classes) or 'not recorded in the file'}"
                label = os.path.splitext(name)[0] + (f"  ·  {len(classes)} classes" if len(classes) > 1 else "")
            except Exception:  # half-copied or not a model; Auto-label reports the error
                tip, label = f"{name}\nCould not be read as an ONNX model.", f"{name} (unreadable)"
            self.model_combo.addItem(label, name)
            self.model_combo.setItemData(self.model_combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        if not models:
            self.model_combo.addItem("No models in models/", None)
        idx = self.model_combo.findData(current) if current else -1
        self.model_combo.setCurrentIndex(max(0, idx))
        self.model_combo.blockSignals(False)

    def _model_class_map(self, model_path: str) -> tuple[dict[int, int] | None, list[str]]:
        """Map a multi-class model's classes onto the project's by name.

        Classes the project lacks are added. A single-class model returns None
        and labels in the active class. Returns (map, added class names).
        """
        try:
            names = model_class_names(model_path)
        except Exception:
            return None, []  # the worker reports why the model will not load
        if len(names) <= 1:
            return None, []
        added = [n for n in dict.fromkeys(names) if n not in self.project.classes]
        for name in added:
            self.project.add_class(name)
        if added:
            self._sync_classes(active=self.class_panel.active_class())
        return {i: self.project.classes.index(n) for i, n in enumerate(names)}, added

    def _start_autolabel(self, names: list[str], overwrite: bool) -> None:
        if not self.project or not names:
            return
        if self._worker is not None and self._worker.isRunning():
            self._status("Auto-labelling already running.")
            return

        self._refresh_models()
        model = self.model_combo.currentData()
        if not model:
            QMessageBox.information(
                self, "No model",
                f"There is no .onnx model in\n{self.models_dir}\n\n"
                "Copy one into that folder and try again. "
                "See 'Add a model' in README.md.",
            )
            return
        model_path = os.path.join(self.models_dir, model)
        class_map, added = self._model_class_map(model_path)

        pairs = [(n, self.project.image_path(n)) for n in names]
        self._worker_overwrite = overwrite
        self._worker = AutoLabelWorker(
            model_path=model_path,
            conf_threshold=float(self.conf_spin.value()),
            target_class_id=self.class_panel.active_class(),
            image_paths=pairs,
            class_map=class_map,
            parent=self,
        )
        self._worker.progress.connect(self._on_autolabel_progress)
        self._worker.imageDone.connect(self._on_autolabel_image)
        self._worker.completed.connect(self._on_autolabel_done)
        self._worker.failed.connect(self._on_autolabel_failed)

        self.progress.setRange(0, len(pairs))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.btn_autolabel.setText("Cancel")
        self._added_classes = added
        self._status(f"Auto-labelling {len(pairs)} image(s) with {model} on {self.accel.label}...")
        self._worker.start()

    def _on_autolabel_progress(self, done: int, total: int, name: str) -> None:
        self.progress.setValue(done)
        if name:
            self._status(f"Auto-labelling {done + 1}/{total}: {name}")

    def _on_autolabel_image(self, name: str, boxes: list) -> None:
        if not self.project:
            return
        # Never clobber existing work unless the user explicitly asked.
        if not self._worker_overwrite and self.project.annotation_count(name) > 0:
            self.project.mark_autolabelled(name)
            return

        img_w = img_h = 0
        if name == self._current_name:
            img_w, img_h = self._img_w, self._img_h
        else:
            img = self._load_qimage(self.project.image_path(name))
            if img is not None:
                img_w, img_h = img.width(), img.height()
        if img_w <= 0 or img_h <= 0:
            return

        try:
            self.project.save_annotations(name, boxes, img_w, img_h)
        except OSError:
            return
        self.project.mark_autolabelled(name)
        self.image_panel.update_count(name, len(boxes))

        if name == self._current_name:
            # Refresh the open image in place so the user sees the baseline.
            self.canvas.set_boxes(boxes)
            self.annotation_panel.set_boxes(boxes, selected=-1)
            self.image_info.setText(
                f"{name}      {img_w} × {img_h} px      {len(boxes)} box(es)"
            )

    def _on_autolabel_done(self, processed: int, found: int, accel: str) -> None:
        self.progress.setVisible(False)
        self.btn_autolabel.setText("Auto-label")
        self._worker = None
        self._refresh_stats()
        msg = (
            f"Auto-label complete: {found} baseline box(es) across {processed} "
            f"image(s) on {accel}. Refine them by editing, adding or deleting."
        )
        if self._added_classes:
            msg += f" Added class(es) from the model: {', '.join(self._added_classes)}."
        self._status(msg)

    def _on_autolabel_failed(self, message: str) -> None:
        self.progress.setVisible(False)
        self.btn_autolabel.setText("Auto-label")
        self._worker = None
        QMessageBox.warning(self, "Auto-labelling failed", message)
        self._status("Auto-labelling failed.")

    def _stop_worker(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._worker.wait(4000)
            self._worker = None
        self.progress.setVisible(False)
        self.btn_autolabel.setText("Auto-label")

    # ==================================================================
    # Keyboard
    # ==================================================================
    def _typing(self) -> bool:
        w = QApplication.focusWidget()
        return isinstance(w, (QLineEdit, QComboBox, QAbstractSpinBox))

    def keyPressEvent(self, event) -> None:
        key = event.key()
        mods = event.modifiers()

        # Let text fields keep their keystrokes.
        if self._typing() and key not in (
            Qt.Key.Key_Escape, Qt.Key.Key_Delete, Qt.Key.Key_Backspace
        ):
            super().keyPressEvent(event)
            return

        # Nudge the selected box: Alt+arrows (1 px, or 10 px with Shift).
        if mods & Qt.KeyboardModifier.AltModifier and key in (
            Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down
        ):
            step = 10.0 if mods & Qt.KeyboardModifier.ShiftModifier else 1.0
            dx = -step if key == Qt.Key.Key_Left else step if key == Qt.Key.Key_Right else 0.0
            dy = -step if key == Qt.Key.Key_Up else step if key == Qt.Key.Key_Down else 0.0
            self.canvas.nudge_selected(dx, dy)
            event.accept()
            return

        if key in (Qt.Key.Key_D, Qt.Key.Key_W):
            self._set_mode(AnnotationCanvas.MODE_DRAW)
        elif key == Qt.Key.Key_V:
            self._set_mode(AnnotationCanvas.MODE_SELECT)
        elif key == Qt.Key.Key_Escape:
            self._set_mode(AnnotationCanvas.MODE_SELECT)
            self.canvas.select(-1)
        elif key in (Qt.Key.Key_N, Qt.Key.Key_Right):
            self._step_image(1)
        elif key in (Qt.Key.Key_P, Qt.Key.Key_Left):
            self._step_image(-1)
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if mods & Qt.KeyboardModifier.ShiftModifier:
                self._clear_current_image()
            else:
                self.canvas.delete_selected()
        elif key == Qt.Key.Key_Tab:
            self.canvas.select_next(1)
        elif key == Qt.Key.Key_Backtab:
            self.canvas.select_next(-1)
        elif key == Qt.Key.Key_F:
            self.canvas.fit_to_view()
        elif key == Qt.Key.Key_A:
            self._autolabel_current()
        elif Qt.Key.Key_1 <= key <= Qt.Key.Key_9:
            index = key - Qt.Key.Key_1
            if self.project and index < len(self.project.classes):
                # With a box selected this reassigns it; otherwise it sets the
                # class the next drawn box will use.
                if self.canvas.selected_index() >= 0:
                    self._change_box_class(self.canvas.selected_index(), index)
                self.class_panel.set_active_class(index)
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    # ==================================================================
    def _status(self, message: str) -> None:
        self.status_label.setText(message)

    def closeEvent(self, event) -> None:
        self._stop_worker()
        super().closeEvent(event)
