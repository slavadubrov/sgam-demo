# /// script
# requires-python = ">=3.11"
# ///
"""Article-compatible entrypoint for the SGAM demo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from sgam_demo.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
