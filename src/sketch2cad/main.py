"""Command-line interface. Contains no image-processing logic."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .processor import detect_file
from .renderer import render


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="sketch2cad",
        description="Convert a hand-drawn sketch photo into a 2D drawing.",
    )
    parser.add_argument("--input", "-i", required=True, type=Path,
                        help="sketch image (jpg, png, ...)")
    parser.add_argument("--output_dir", "-o", default=Path("out"), type=Path,
                        help="output folder (default: ./out)")
    parser.add_argument("--title", "-t", default="Untitled",
                        help="drawing title for the title block")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        drawing = detect_file(args.input)
        png, pdf = render(
            drawing, args.output_dir, args.title, basename=args.input.stem
        )
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if drawing.is_empty:
        print("Warning: no geometry detected; the sheet is blank.",
              file=sys.stderr)
    print(
        f"Detected {len(drawing.lines)} line(s), "
        f"{len(drawing.rectangles)} rectangle(s), "
        f"{len(drawing.circles)} circle(s)."
    )
    print(f"PNG: {png}\nPDF: {pdf}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
