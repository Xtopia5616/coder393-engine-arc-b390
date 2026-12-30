"""Start the regular launcher with the isolated embedded Python distribution."""
from pathlib import Path
import sys

# Embedded Python ignores PYTHONPATH and does not add the script folder to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launcher.run import main

if __name__ == "__main__":
    sys.exit(main())
