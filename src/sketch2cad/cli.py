"""Alias so that ``python -m sketch2cad.cli`` works like ``sketch2cad.main``."""

import sys

from .main import main

if __name__ == "__main__":
    sys.exit(main())
