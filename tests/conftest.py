"""Pytest path setup.

phage.marrow.agent imports agents.*, which sits next to src/ and is not part of the
installed package, so the repo root must be on sys.path before that import.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
