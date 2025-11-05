import os
from pathlib import Path

# must be run before logging
if os.environ.get("PROJECT_ROOT", None) is None:
    os.environ.setdefault("PROJECT_ROOT", str(Path(__file__).resolve().parent.parent.parent))

import logging
from .paths import LOGS_DIR
from .logger import setup_logging

# setup_logging(LOGS_DIR)
setup_logging(LOGS_DIR, log_level=logging.DEBUG)
