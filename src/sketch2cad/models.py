"""Pydantic data models describing detected geometry.

All coordinates are in image pixels: origin top-left, x to the right, y down.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    """Immutable base model that rejects unknown fields and NaN/inf."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Point(_Frozen):
    """A 2D point."""

    x: float
    y: float


class LineSegment(_Frozen):
    """A straight segment between two points."""

    start: Point
    end: Point

    @property
    def length(self) -> float:
        """Euclidean length of the segment."""
        return math.hypot(self.end.x - self.start.x, self.end.y - self.start.y)


class Circle(_Frozen):
    """A circle given by centre and radius."""

    center: Point
    radius: float = Field(gt=0)


class Rectangle(_Frozen):
    """A rectangle with guaranteed right angles.

    ``angle`` is the rotation in degrees of the ``width`` side from the x axis.
    """

    center: Point
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    angle: float = 0.0

    def corners(self) -> list[Point]:
        """Return the corners: top-left, top-right, bottom-right, bottom-left."""
        rad = math.radians(self.angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        half_w, half_h = self.width / 2, self.height / 2
        offsets = (
            (-half_w, -half_h),
            (half_w, -half_h),
            (half_w, half_h),
            (-half_w, half_h),
        )
        return [
            Point(
                x=self.center.x + dx * cos_a - dy * sin_a,
                y=self.center.y + dx * sin_a + dy * cos_a,
            )
            for dx, dy in offsets
        ]


class TechnicalDrawing(_Frozen):
    """All geometry detected in one sketch."""

    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    lines: tuple[LineSegment, ...] = ()
    rectangles: tuple[Rectangle, ...] = ()
    circles: tuple[Circle, ...] = ()

    @property
    def is_empty(self) -> bool:
        """True when no geometry was detected."""
        return not (self.lines or self.rectangles or self.circles)
