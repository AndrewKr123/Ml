"""Тонкая обёртка: python scripts/compare.py"""

import sys

from mlcourse.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["compare", *sys.argv[1:]]))
