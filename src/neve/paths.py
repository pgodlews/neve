"""Where the data lives. Set NEVE_DATA to the folder that holds week-2025-01-20/ etc.
(default: ./data)."""
import os, pathlib

DATA = pathlib.Path(os.environ.get("NEVE_DATA") or os.environ.get("ERA5C_DATA") or "data")
WEEK = str(DATA / "week-2025-01-20")
