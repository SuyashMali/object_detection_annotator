#!/usr/bin/env python3
"""Launcher kept at the repository root: `python annotate.py`."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from annotator.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
