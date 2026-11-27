"""Entry point for the detection annotator.

    python -m annotator          # from the repository root
"""
from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QApplication

from annotator.core.detector import find_models
from annotator.core.runtime import describe_runtime
from annotator.ui.main_window import MainWindow

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")


def main() -> int:
    print(f"[annotator] {describe_runtime()}")

    models = find_models(MODELS_DIR)
    if models:
        print(f"[annotator] Models: {', '.join(models)}")
    else:
        print(
            f"[annotator] Warning: no .onnx model in {MODELS_DIR}.\n"
            "[annotator] Manual annotation works; auto-labelling needs a model.\n"
            "[annotator] See 'Add a model' in README.md."
        )

    app = QApplication(sys.argv)
    app.setApplicationName("Detection Annotator")

    window = MainWindow(models_dir=MODELS_DIR)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
