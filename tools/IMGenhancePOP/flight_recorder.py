from __future__ import annotations

import sys
from pathlib import Path

# Resolve parent directory to import root flight_recorder
PARENT_DIR = Path(__file__).resolve().parent.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from flight_recorder import FlightRecorder

__all__ = ["FlightRecorder"]
