# tests/conftest.py

import sys
from pathlib import Path

# Ensure emotion_ai source directory is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "emotion_ai"))
