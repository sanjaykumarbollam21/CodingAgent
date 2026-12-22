from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Allow pytest collection of modules that import skyre.py in CI environments
# without a local .env or GOOGLE_API_KEY; explicit missing-key tests still
# clear the variable via monkeypatch.
os.environ.setdefault("GOOGLE_API_KEY", "test-ci-placeholder-google-api-key")
