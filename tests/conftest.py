"""Pytest configuration — adds project root to sys.path so `src.*` imports resolve."""

import sys
from pathlib import Path

# Insert project root so tests can do `from src.models.pitstop import ...`
sys.path.insert(0, str(Path(__file__).parent.parent))
