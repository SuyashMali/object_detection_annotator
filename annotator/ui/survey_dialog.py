"""Options dialog shown before a survey session is converted into a project."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QDialog, QDialogButtonBox, QGroupBox, QHBoxLayout,
    QLabel, QRadioButton, QSpinBox, QVBoxLayout,
)

from annotator.core.survey import (
    MAIN_VIEW, REMOVED_DIR, Options, Session, plan_conversion,
)
from annotator.ui.theme import MUTED

DEFAULT_EVERY_NTH = 10
DIALOG_WIDTH = 560
BOTH = "both"


def _views(counts) -> str:
    order = [MAIN_VIEW] + sorted(v for v in counts if v != MAIN_VIEW)
    return " · ".join(f"{v} {counts[v]}" for v in order if counts.get(v))


class SurveyConvertDialog(QDialog):
    """Pick thinning / side-view options and preview their effect live."""

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("Convert survey session")
        self.setMinimumWidth(DIALOG_WIDTH)

        lay = QVBoxLayout(self)
        lay.setSpacing(12)

        title = QLabel("<b>Convert this survey session into an annotation project?</b>")
        found_lines = [
            f"{len(session.frames)} frame(s): {_views(session.views)}",
            f"{session.box_count} recorded box(es) in {len(session.records)} JSON record(s)",
        ]
        found = QLabel("<br>".join(found_lines))
        found.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(title)
        lay.addWidget(found)
        if session.raw_detections > session.box_count:
            unrecorded = QLabel(
                f"The model made {session.raw_detections} detection(s) in this session, "
                "but the vehicle saves boxes only for potholes its tracker has confirmed "
                f"({session.box_count}, tracker predictions included). Detections that "
                "never became a confirmed pothole were saved only as a count and cannot "
                "be imported; run Auto-label on those frames to get model boxes for them."
            )
            unrecorded.setWordWrap(True)
            unrecorded.setStyleSheet(f"color: {MUTED};")
            lay.addWidget(unrecorded)

        # --- every nth frame ---
        thin = QGroupBox("Consecutive frames")
        thin_col = QVBoxLayout(thin)
        row = QHBoxLayout()
        self.thin_check = QCheckBox("Keep only every")
        self.nth_spin = QSpinBox()
        self.nth_spin.setRange(2, 10_000)
        self.nth_spin.setValue(DEFAULT_EVERY_NTH)
        self.nth_spin.setEnabled(False)
        row.addWidget(self.thin_check)
        row.addWidget(self.nth_spin)
        row.addWidget(QLabel("th frame, across all views"))
        row.addStretch(1)
        thin_col.addLayout(row)
        self.keep_det_check = QCheckBox("Always keep frames with detections")
        self.keep_det_check.setChecked(True)
        self.keep_det_check.setEnabled(False)
        self.keep_det_check.setToolTip(
            "Thin only frames without detections, so every recorded box is kept."
        )
        thin_col.addWidget(self.keep_det_check)
        lay.addWidget(thin)
        self.thin_check.toggled.connect(self.nth_spin.setEnabled)
        self.thin_check.toggled.connect(self.keep_det_check.setEnabled)

        # --- side views ---
        self.side_check: QCheckBox | None = None
        self.side_group = QButtonGroup(self)
        sides = session.side_views
        if sides:
            box = QGroupBox("Side views")
            col = QVBoxLayout(box)
            self.side_check = QCheckBox("Remove the frames of")
            col.addWidget(self.side_check)
            radios = QHBoxLayout()
            choices = sides + ([BOTH] if len(sides) > 1 else [])
            for choice in choices:
                rb = QRadioButton(choice.capitalize())
                rb.setProperty("choice", choice)
                rb.setEnabled(False)
                self.side_group.addButton(rb)
                radios.addWidget(rb)
                if choice == choices[-1]:
                    rb.setChecked(True)
            radios.addStretch(1)
            col.addLayout(radios)
            lay.addWidget(box)
            self.side_check.toggled.connect(
                lambda on: [b.setEnabled(on) for b in self.side_group.buttons()]
            )

        # --- live preview ---
        self.preview = QLabel()
        self.preview.setTextFormat(Qt.TextFormat.RichText)
        self.preview.setWordWrap(True)
        lay.addWidget(self.preview)

        note = QLabel(
            "frames/ is renamed to images/ (moved, not copied). Removed frames and "
            f"their JSON records are moved to {REMOVED_DIR}/, never deleted. depth/ "
            "and the session files are not changed. Anything that reads frames/ "
            "from this session will no longer find the images."
        )
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {MUTED};")
        lay.addWidget(note)

        buttons = QDialogButtonBox()
        self.convert_button = buttons.addButton("Convert", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.convert_button.setDefault(True)
        lay.addWidget(buttons)

        self.thin_check.toggled.connect(self._update_preview)
        self.nth_spin.valueChanged.connect(self._update_preview)
        self.keep_det_check.toggled.connect(self._update_preview)
        if self.side_check is not None:
            self.side_check.toggled.connect(self._update_preview)
            self.side_group.buttonToggled.connect(self._update_preview)
        self._update_preview()

    # ------------------------------------------------------------------
    def options(self) -> Options:
        nth = self.nth_spin.value() if self.thin_check.isChecked() else 1
        remove: frozenset[str] = frozenset()
        if self.side_check is not None and self.side_check.isChecked():
            choice = self.side_group.checkedButton().property("choice")
            remove = frozenset(self.session.side_views if choice == BOTH else [choice])
        return Options(
            every_nth=nth,
            keep_detections=self.keep_det_check.isChecked(),
            remove_views=remove,
        )

    def _update_preview(self, *_):
        plan = plan_conversion(self.session, self.options())
        lines = [
            f"<b>Keeps {len(plan.keep)} of {len(self.session.frames)} image(s)</b>"
            + (f" ({_views(plan.kept_views)})" if plan.kept_views else "")
        ]
        if plan.drop:
            lines.append(
                f"Moves {len(plan.drop)} image(s) and {len(plan.drop_records)} JSON "
                f"record(s) to {REMOVED_DIR}/"
            )
        labels = [f"{plan.boxes} of {self.session.box_count} recorded box(es) "
                  f"on {plan.labelled} image(s)",
                  f"{plan.background} background (blank label)"]
        if plan.unlabelled:
            labels.append(f"{plan.unlabelled} unlabelled - no detection record")
        lines.append("Labels: " + " · ".join(labels))
        self.preview.setText("<br>".join(lines))
        self.convert_button.setEnabled(bool(plan.keep))
        self._fit_height()

    def _fit_height(self) -> None:
        # sizeHint ignores how tall word-wrapped labels get at a given width,
        # which squeezes the option groups; size from height-for-width instead.
        width = max(self.width(), DIALOG_WIDTH)
        needed = self.layout().totalHeightForWidth(width)
        self.setMinimumHeight(needed)
        if self.height() < needed:
            self.resize(width, needed)
