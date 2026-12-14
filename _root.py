"""Imported first by every script, for its side effect only: make the project folder the working directory.

All scripts read and write relative paths (dataset.csv, results/, out/, papers/, docs/). Importing this module
first means they work no matter where they are launched from, e.g. `python "/path/to/project/model.py"`.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
