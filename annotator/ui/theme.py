"""
annotator/ui/theme.py
Light design system for the annotation tool -- calm paper ground, generous
spacing, a single blue accent, and monospace for every numeric readout.
Palette matches the detection app so the two tools feel like one product.
"""

PAPER = "#FFFFFF"
GROUND = "#F4F6FA"
PANEL = "#F8FAFC"
INK = "#111826"
MUTED = "#5B6779"
FAINT = "#8894A5"
LINE = "#E3E8EF"
LINE_STRONG = "#CBD5E1"
BLUE = "#17418F"
BLUE_LIGHT = "#EAF0FA"
BLUE_DARK = "#123472"
RED = "#B3261E"
GREEN = "#12805C"
AMBER_BG = "#FBF3E3"
AMBER_INK = "#6B5423"
AMBER_LINE = "#C08A2E"

# Canvas surround -- deliberately darker than the panels so the image reads as
# the focal object and box outlines stay legible past the image edge.
CANVAS_BG = "#E7EBF1"

# Menlo first: it ships with macOS, so Qt resolves the stack without paying
# the font-alias lookup for a missing family. Linux (Jetson) falls to DejaVu.
MONO = 'Menlo, Consolas, "DejaVu Sans Mono", "Liberation Mono", "Courier New", monospace'

# Family list for painted (non-QSS) text. Qt resolves the first family that
# exists, so this covers macOS, the Jetson's Linux and Windows without the
# "missing font family" fallback warning.
MONO_FAMILIES = [
    "Menlo", "Consolas", "DejaVu Sans Mono", "Liberation Mono",
    "Courier New", "monospace",
]


def mono_font(point_size: int = 9, bold: bool = False):
    """A monospace QFont that resolves on every target platform."""
    from PySide6.QtGui import QFont

    font = QFont()
    font.setFamilies(MONO_FAMILIES)
    font.setPointSize(point_size)
    font.setBold(bold)
    font.setStyleHint(QFont.StyleHint.Monospace)
    return font

STYLESHEET = f"""
QWidget {{
    background-color: {GROUND};
    color: {INK};
    /* No font-family: Qt already uses the platform's system UI font, which
       looks native on macOS and on the Jetson's Linux desktop. Naming CSS
       keywords like -apple-system only costs a font-alias lookup. */
    font-size: 13px;
}}
QMainWindow {{ background-color: {GROUND}; }}

/* ---------- Header ---------- */
QFrame#Header {{
    background-color: {PAPER};
    border: none;
    border-bottom: 2px solid {BLUE};
}}
QLabel#AppTitle {{
    font-size: 16px;
    font-weight: 700;
    color: {BLUE};
    background: transparent;
}}
QLabel#ProjectPath {{
    font-family: {MONO};
    font-size: 10.5px;
    color: {MUTED};
    background: transparent;
}}
QLabel#AccelChip {{
    font-family: {MONO};
    font-size: 10px;
    font-weight: 600;
    color: {GREEN};
    background-color: #EAF7F1;
    border: 1px solid #B8E0D0;
    border-radius: 4px;
    padding: 4px 9px;
}}
QLabel#AccelChipCpu {{
    font-family: {MONO};
    font-size: 10px;
    font-weight: 600;
    color: {AMBER_INK};
    background-color: {AMBER_BG};
    border: 1px solid {AMBER_LINE};
    border-radius: 4px;
    padding: 4px 9px;
}}

/* ---------- Toolbar ---------- */
QFrame#Toolbar {{
    background-color: {PAPER};
    border: none;
    border-bottom: 1px solid {LINE};
}}
QFrame#VSep {{ background-color: {LINE}; max-width: 1px; border: none; }}
QLabel#ToolLabel {{
    font-size: 11.5px;
    color: {MUTED};
    background: transparent;
}}
QLabel#ModeChip {{
    font-family: {MONO};
    font-size: 10.5px;
    font-weight: 700;
    color: #FFFFFF;
    background-color: {BLUE};
    border-radius: 4px;
    padding: 5px 10px;
}}

/* ---------- Panels ---------- */
QFrame#Panel {{
    background-color: {PAPER};
    border: 1px solid {LINE};
    border-radius: 10px;
}}
QLabel#PanelTitle {{
    font-family: {MONO};
    font-size: 10px;
    font-weight: 700;
    color: {FAINT};
    background: transparent;
    padding: 2px 0px;
}}
QLabel#Hint {{
    font-size: 11.5px;
    color: {MUTED};
    background: transparent;
}}
QLabel#StatValue {{
    font-family: {MONO};
    font-size: 12px;
    font-weight: 600;
    color: {INK};
    background: transparent;
}}

/* ---------- Buttons ---------- */
QPushButton {{
    font-weight: 600;
    font-size: 12.5px;
    border-radius: 6px;
    padding: 8px 14px;
}}
QPushButton#Primary {{
    background-color: {BLUE};
    color: #FFFFFF;
    border: 1px solid {BLUE};
}}
QPushButton#Primary:hover {{ background-color: {BLUE_DARK}; }}
QPushButton#Primary:disabled {{
    background-color: #DCE3EC; border-color: #DCE3EC; color: #9AA5B3;
}}

QPushButton#Ghost {{
    background-color: {PAPER};
    color: #3B4757;
    border: 1px solid {LINE_STRONG};
}}
QPushButton#Ghost:hover {{ background-color: {PANEL}; border-color: {MUTED}; }}
QPushButton#Ghost:disabled {{ color: #B4BECB; border-color: {LINE}; }}
QPushButton#Ghost:checked {{
    background-color: {BLUE_LIGHT};
    border-color: {BLUE};
    color: {BLUE};
}}

QPushButton#Danger {{
    background-color: {PAPER};
    color: {RED};
    border: 1px solid #F0C4C2;
}}
QPushButton#Danger:hover {{ background-color: #FEF2F2; border-color: {RED}; }}
QPushButton#Danger:disabled {{ color: #DCC3C2; border-color: {LINE}; }}

QPushButton#IconBtn {{
    background-color: {PAPER};
    color: #3B4757;
    border: 1px solid {LINE_STRONG};
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 13px;
    font-weight: 700;
}}
QPushButton#IconBtn:hover {{ background-color: {PANEL}; border-color: {MUTED}; }}
QPushButton#IconBtn:disabled {{ color: #C3CBD6; border-color: {LINE}; }}

/* ---------- Lists ---------- */
QListWidget {{
    background-color: {PAPER};
    border: 1px solid {LINE};
    border-radius: 8px;
    padding: 4px;
    outline: none;
}}
QListWidget::item {{
    padding: 7px 8px;
    border-radius: 6px;
    color: {INK};
}}
QListWidget::item:hover {{ background-color: {PANEL}; }}
QListWidget::item:selected {{
    background-color: {BLUE_LIGHT};
    color: {BLUE};
}}

/* ---------- Inputs ---------- */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background-color: {PAPER};
    border: 1px solid {LINE_STRONG};
    border-radius: 6px;
    padding: 6px 9px;
    min-height: 18px;
    selection-background-color: {BLUE_LIGHT};
    selection-color: {BLUE};
}}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
    border-color: {BLUE};
}}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{
    background-color: {PAPER};
    border: 1px solid {LINE_STRONG};
    border-radius: 6px;
    selection-background-color: {BLUE_LIGHT};
    selection-color: {BLUE};
    padding: 4px;
}}

/* ---------- Slider ---------- */
QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {BLUE}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {PAPER}; border: 2px solid {BLUE};
    width: 12px; height: 12px; margin: -6px 0; border-radius: 8px;
}}

/* ---------- Progress ---------- */
QProgressBar {{
    background-color: {LINE};
    border: none; border-radius: 3px; height: 6px;
    text-align: center; color: transparent;
}}
QProgressBar::chunk {{ background-color: {BLUE}; border-radius: 3px; }}

/* ---------- Splitter ---------- */
QSplitter::handle {{ background-color: transparent; }}
QSplitter::handle:horizontal {{ width: 10px; }}

/* ---------- Scrollbars ---------- */
QScrollArea {{ border: none; background-color: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{
    background: {LINE_STRONG}; border-radius: 5px; min-height: 30px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{
    background: {LINE_STRONG}; border-radius: 5px; min-width: 30px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}

/* ---------- Status bar ---------- */
QFrame#StatusBar {{
    background-color: {PAPER};
    border: none;
    border-top: 1px solid {LINE};
}}
QLabel#StatusText {{ font-size: 11.5px; color: {MUTED}; background: transparent; }}
QLabel#SaveChip {{
    font-family: {MONO};
    font-size: 10px;
    font-weight: 600;
    color: {GREEN};
    background: transparent;
}}

QMessageBox, QDialog {{ background-color: {PAPER}; }}
QToolTip {{
    background-color: {INK}; color: #FFFFFF;
    border: none; border-radius: 4px; padding: 5px 8px;
}}
"""
