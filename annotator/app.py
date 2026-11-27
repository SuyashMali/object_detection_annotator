"""Entry point for the detection annotator.

    python -m annotator          # from the repository root
"""
from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QApplication

from annotator.core.detector import MODEL_SPECS
from annotator.core.runtime import describe_runtime
from annotator.ui.main_window import MainWindow

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")


def main() -> int:
    print(f"[annotator] {describe_runtime()}")

    missing = [
        spec["filename"]
        for spec in MODEL_SPECS.values()
        if not os.path.exists(os.path.join(MODELS_DIR, spec["filename"]))
    ]
    if missing:
        print(
            f"[annotator] Warning: {', '.join(missing)} not found in {MODELS_DIR}.\n"
            "[annotator] Manual annotation works; auto-labelling needs the weights.\n"
            "[annotator] See 'Add the model' in README.md."
        )

    app = QApplication(sys.argv)
    app.setApplicationName("Detection Annotator")

    window = MainWindow(models_dir=MODELS_DIR)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
