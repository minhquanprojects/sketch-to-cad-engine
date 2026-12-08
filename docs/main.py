"""Command-line interface. Contains no image-processing logic."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .contracts import SketchIR
from .pipeline import run_sketch_pipeline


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
        sketch_ir, figure = run_sketch_pipeline(args.input)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        png = args.output_dir / f"{args.input.stem}.png"
        pdf = args.output_dir / f"{args.input.stem}.pdf"
        display_title = (
            args.title if len(args.title) <= 40 else args.title[:39] + "…"
        )
        for text in figure.axes[0].texts:
            if text.get_text() == "Untitled":
                text.set_text(display_title)
        figure.savefig(png, dpi=300)
        figure.savefig(pdf)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(_summarize(sketch_ir))
    print(f"PNG: {png}\nPDF: {pdf}")
    return 0


def _summarize(sketch_ir: SketchIR) -> str:
    """Return a concise summary of solved sketch geometry."""
    outline_type = (
        "circle" if sketch_ir.outline.center is not None else "polygon"
    )
    return (
        f"SketchIR: {outline_type} outline, {len(sketch_ir.holes)} hole(s), "
        f"{len(sketch_ir.centerlines)} centerline(s)."
    )


if __name__ == "__main__":
    sys.exit(main())
