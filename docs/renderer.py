"""Render a :class:`TechnicalDrawing` to an A4 sheet (PNG and PDF).

The Matplotlib object API is used (no ``pyplot``), so no GUI backend or global
figure state is involved.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Circle as CirclePatch
from matplotlib.patches import Polygon
from matplotlib.patches import Rectangle as RectPatch

from .models import TechnicalDrawing
from .contracts import SketchIR

XY = tuple[float, float]

_MM_PER_INCH = 25.4
_MARGIN = 10.0
_TITLE_W, _TITLE_H = 100.0, 30.0
_OBJECT_LW = 1.4  # visible outlines
_THIN_LW = 0.5  # dimensions and centre lines
_CENTER_STYLE = (0, (10, 3, 2, 3))


def _bounds(drawing: TechnicalDrawing) -> tuple[float, float, float, float]:
    """Bounding box (xmin, ymin, xmax, ymax) of all geometry."""
    xs: list[float] = []
    ys: list[float] = []
    for line in drawing.lines:
        xs += [line.start.x, line.end.x]
        ys += [line.start.y, line.end.y]
    for rect in drawing.rectangles:
        for corner in rect.corners():
            xs.append(corner.x)
            ys.append(corner.y)
    for circle in drawing.circles:
        xs += [circle.center.x - circle.radius, circle.center.x + circle.radius]
        ys += [circle.center.y - circle.radius, circle.center.y + circle.radius]
    if not xs:
        return 0.0, 0.0, float(drawing.image_width), float(drawing.image_height)
    return min(xs), min(ys), max(xs), max(ys)


def _dimension(ax, p1: XY, p2: XY, offset: float, text: str) -> None:
    """Draw a dimension line parallel to p1-p2, ``offset`` mm to its left."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return
    nx, ny = -dy / length, dx / length
    a = (p1[0] + nx * offset, p1[1] + ny * offset)
    b = (p2[0] + nx * offset, p2[1] + ny * offset)
    for start, end in ((p1, a), (p2, b)):  # extension lines
        ax.plot([start[0], end[0]], [start[1], end[1]], "k", lw=_THIN_LW)
    ax.annotate(
        "",
        xy=b,
        xytext=a,
        arrowprops={
            "arrowstyle": "<|-|>",
            "color": "black",
            "lw": _THIN_LW,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 7,
        },
    )
    angle = math.degrees(math.atan2(dy, dx))
    if angle > 90 or angle <= -90:
        angle += 180
    ax.text(
        (a[0] + b[0]) / 2,
        (a[1] + b[1]) / 2,
        text,
        rotation=angle,
        rotation_mode="anchor",
        ha="center",
        va="center",
        fontsize=7,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
    )


def _draw_geometry(
    ax,
    drawing: TechnicalDrawing,
    to_page: Callable[[float, float], XY],
    scale: float,
) -> None:
    """Draw shapes and their dimensions. Dimension values are in pixels."""
    for line in drawing.lines:
        p1 = to_page(line.start.x, line.start.y)
        p2 = to_page(line.end.x, line.end.y)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "k", lw=_OBJECT_LW)
        _dimension(ax, p1, p2, 5, f"{line.length:.0f}")

    for rect in drawing.rectangles:
        tl, tr, br, bl = (to_page(c.x, c.y) for c in rect.corners())
        ax.add_patch(
            Polygon([tl, tr, br, bl], fill=False, lw=_OBJECT_LW, color="black")
        )
        # Width below the rectangle, height on its left, both outside.
        _dimension(ax, bl, br, -7, f"{rect.width:.0f}")
        _dimension(ax, bl, tl, 7, f"{rect.height:.0f}")

    for circle in drawing.circles:
        cx, cy = to_page(circle.center.x, circle.center.y)
        radius = circle.radius * scale
        ax.add_patch(
            CirclePatch(
                (cx, cy), radius, fill=False, lw=_OBJECT_LW, color="black"
            )
        )
        reach = radius + 3
        for xs, ys in (
            ([cx - reach, cx + reach], [cy, cy]),
            ([cx, cx], [cy - reach, cy + reach]),
        ):
            ax.plot(xs, ys, color="black", lw=_THIN_LW, ls=_CENTER_STYLE)
        edge = (cx + radius * math.cos(math.pi / 4),
                cy + radius * math.sin(math.pi / 4))
        ax.annotate(
            f"Ø{2 * circle.radius:.0f}",
            xy=edge,
            xytext=(edge[0] + 7, edge[1] + 7),
            fontsize=7,
            arrowprops={"arrowstyle": "-|>", "lw": _THIN_LW, "color": "black"},
        )


def _draw_sheet(ax, page_w: float, page_h: float, title: str, date: str) -> None:
    """Draw the border frame and the title block (bottom right)."""
    ax.add_patch(
        RectPatch(
            (_MARGIN, _MARGIN),
            page_w - 2 * _MARGIN,
            page_h - 2 * _MARGIN,
            fill=False,
            lw=1.6,
        )
    )
    x0, y0 = page_w - _MARGIN - _TITLE_W, _MARGIN
    ax.add_patch(RectPatch((x0, y0), _TITLE_W, _TITLE_H, fill=False, lw=1.2))
    for y in (y0 + 10, y0 + 20):
        ax.plot([x0, x0 + _TITLE_W], [y, y], "k", lw=_THIN_LW)
    ax.plot([x0 + 50, x0 + 50], [y0, y0 + 10], "k", lw=_THIN_LW)

    shown = title if len(title) <= 40 else title[:39] + "…"
    cells = (
        (x0 + 2, y0 + 25, shown, 10 if len(shown) <= 30 else 8),
        (x0 + 2, y0 + 15, "Đơn vị: tương đối (pixel ảnh), không theo tỷ lệ", 7),
        (x0 + 2, y0 + 5, f"Ngày: {date}", 7),
        (x0 + 52, y0 + 5, "Sketch2CAD-Engine", 7),
    )
    for x, y, text, size in cells:
        # parse_math=False: a "$" in a user title must not be read as TeX.
        ax.text(x, y, text, fontsize=size, va="center", parse_math=False)


def render(
    drawing: TechnicalDrawing | SketchIR,
    output_dir: str | Path,
    title: str = "Untitled",
    basename: str = "drawing",
    dpi: int = 300,
) -> tuple[Path, Path]:
    """Write ``<basename>.png`` and ``<basename>.pdf`` into ``output_dir``.

    Args:
        drawing: Geometry to draw.
        output_dir: Destination folder, created if missing.
        title: Text for the title block.
        basename: Output file name without extension.
        dpi: Resolution of the PNG.

    Returns:
        Paths of the PNG and PDF files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(drawing, SketchIR):
        figure = render_sketch_ir(drawing, title)
        png_path = output_dir / f"{basename}.png"
        pdf_path = output_dir / f"{basename}.pdf"
        figure.savefig(png_path, dpi=dpi)
        figure.savefig(pdf_path)
        return png_path, pdf_path

    xmin, ymin, xmax, ymax = _bounds(drawing)
    landscape = (xmax - xmin) >= (ymax - ymin)
    page_w, page_h = (297.0, 210.0) if landscape else (210.0, 297.0)

    figure = Figure(figsize=(page_w / _MM_PER_INCH, page_h / _MM_PER_INCH))
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, page_w)
    ax.set_ylim(0, page_h)
    ax.set_aspect("equal")
    ax.axis("off")

    # Drawing area: inside the frame, above the title block, room for labels.
    left, right = _MARGIN + 18, page_w - _MARGIN - 18
    bottom, top = _MARGIN + _TITLE_H + 15, page_h - _MARGIN - 15
    span_x, span_y = max(xmax - xmin, 1.0), max(ymax - ymin, 1.0)
    scale = min((right - left) / span_x, (top - bottom) / span_y)
    mid_x, mid_y = (xmin + xmax) / 2, (ymin + ymax) / 2

    def to_page(x: float, y: float) -> XY:
        """Image pixels (y down) to page millimetres (y up)."""
        return (
            (left + right) / 2 + (x - mid_x) * scale,
            (bottom + top) / 2 - (y - mid_y) * scale,
        )

    _draw_geometry(ax, drawing, to_page, scale)
    _draw_sheet(ax, page_w, page_h, title, dt.date.today().isoformat())

    png_path = output_dir / f"{basename}.png"
    pdf_path = output_dir / f"{basename}.pdf"
    figure.savefig(png_path, dpi=dpi)
    figure.savefig(pdf_path)
    return png_path, pdf_path


def render_sketch_ir(
    sketch_ir: SketchIR,
    title: str = "Untitled",
) -> Figure:
    """Render a solved sketch representation as an ISO-style drawing."""
    xs: list[float] = []
    ys: list[float] = []

    if sketch_ir.outline.vertices is not None:
        outline_points = list(sketch_ir.outline.vertices)
    else:
        center = sketch_ir.outline.center
        radius = sketch_ir.outline.radius
        if center is None or radius is None:
            raise ValueError("SketchIR has an incomplete circular outline")
        outline_points = [
            (center[0] - radius, center[1] - radius),
            (center[0] + radius, center[1] + radius),
        ]
    xs.extend(point[0] for point in outline_points)
    ys.extend(point[1] for point in outline_points)

    for hole in sketch_ir.holes:
        xs.extend((hole.center[0] - hole.radius, hole.center[0] + hole.radius))
        ys.extend((hole.center[1] - hole.radius, hole.center[1] + hole.radius))
    for centerline in sketch_ir.centerlines:
        xs.extend((centerline.start[0], centerline.end[0]))
        ys.extend((centerline.start[1], centerline.end[1]))

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    landscape = (xmax - xmin) >= (ymax - ymin)
    page_w, page_h = (297.0, 210.0) if landscape else (210.0, 297.0)

    figure = Figure(figsize=(page_w / _MM_PER_INCH, page_h / _MM_PER_INCH))
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, page_w)
    ax.set_ylim(0, page_h)
    ax.set_aspect("equal")
    ax.axis("off")

    left, right = _MARGIN + 18, page_w - _MARGIN - 18
    bottom, top = _MARGIN + _TITLE_H + 15, page_h - _MARGIN - 15
    span_x, span_y = max(xmax - xmin, 1.0), max(ymax - ymin, 1.0)
    scale = min((right - left) / span_x, (top - bottom) / span_y)
    mid_x, mid_y = (xmin + xmax) / 2, (ymin + ymax) / 2

    def to_page(x: float, y: float) -> XY:
        return (
            (left + right) / 2 + (x - mid_x) * scale,
            (bottom + top) / 2 - (y - mid_y) * scale,
        )

    if sketch_ir.outline.vertices is not None:
        polygon_points = [
            to_page(*point) for point in sketch_ir.outline.vertices
        ]
        ax.add_patch(
            Polygon(
                polygon_points,
                closed=True,
                fill=False,
                linewidth=_OBJECT_LW,
                edgecolor="black",
            )
        )
        centroid = (
            sum(point[0] for point in polygon_points) / len(polygon_points),
            sum(point[1] for point in polygon_points) / len(polygon_points),
        )
        for index, first in enumerate(polygon_points):
            second = polygon_points[(index + 1) % len(polygon_points)]
            dx, dy = second[0] - first[0], second[1] - first[1]
            midpoint = (
                (first[0] + second[0]) / 2,
                (first[1] + second[1]) / 2,
            )
            normal = (-dy, dx)
            toward_center = (
                normal[0] * (centroid[0] - midpoint[0])
                + normal[1] * (centroid[1] - midpoint[1])
            )
            offset = -7 if toward_center > 0 else 7
            _dimension(
                ax,
                first,
                second,
                offset,
                f"{math.dist(first, second) / scale:.0f}",
            )
    else:
        center = sketch_ir.outline.center
        radius = sketch_ir.outline.radius
        if center is None or radius is None:
            raise ValueError("SketchIR has an incomplete circular outline")
        page_center = to_page(*center)
        page_radius = radius * scale
        ax.add_patch(
            CirclePatch(
                page_center,
                page_radius,
                fill=False,
                linewidth=_OBJECT_LW,
                edgecolor="black",
            )
        )
        edge = (
            page_center[0] + page_radius / math.sqrt(2),
            page_center[1] + page_radius / math.sqrt(2),
        )
        ax.annotate(
            f"Ø{2 * radius:.0f}",
            xy=edge,
            xytext=(edge[0] + 8, edge[1] + 8),
            fontsize=7,
            arrowprops={"arrowstyle": "-|>", "lw": _THIN_LW, "color": "black"},
        )

    for hole in sketch_ir.holes:
        page_center = to_page(*hole.center)
        page_radius = hole.radius * scale
        ax.add_patch(
            CirclePatch(
                page_center,
                page_radius,
                fill=False,
                linewidth=_OBJECT_LW,
                edgecolor="black",
            )
        )
        edge = (
            page_center[0] + page_radius / math.sqrt(2),
            page_center[1] + page_radius / math.sqrt(2),
        )
        ax.annotate(
            f"Ø{2 * hole.radius:.0f}",
            xy=edge,
            xytext=(edge[0] + 7, edge[1] + 7),
            fontsize=7,
            arrowprops={"arrowstyle": "-|>", "lw": _THIN_LW, "color": "black"},
        )

    for centerline in sketch_ir.centerlines:
        start = to_page(*centerline.start)
        end = to_page(*centerline.end)
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color="#00549f",
            linewidth=_THIN_LW,
            linestyle=_CENTER_STYLE,
        )

    _draw_sheet(ax, page_w, page_h, title, dt.date.today().isoformat())
    return figure
