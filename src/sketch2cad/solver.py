"""Resolve raw sketch geometry into a validated intermediate representation."""

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .contracts import Centerline, Hole, PlateOutline, SketchIR
from .detector import RawGeometry


def _point(value: object) -> np.ndarray:
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)):
        raise ValueError("Geometry points must contain two finite coordinates")
    return point


def _line_intersection(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
) -> np.ndarray | None:
    first_direction = first_end - first_start
    second_direction = second_end - second_start
    denominator = float(
        first_direction[0] * second_direction[1]
        - first_direction[1] * second_direction[0]
    )
    if abs(denominator) < 1e-8:
        return None
    difference = second_start - first_start
    parameter = float(
        (
            difference[0] * second_direction[1]
            - difference[1] * second_direction[0]
        )
        / denominator
    )
    return first_start + parameter * first_direction


def _snap_polygon(
    raw_vertices: list[object], stroke_width: float
) -> list[tuple[float, float]]:
    vertices = [_point(vertex) for vertex in raw_vertices]
    if (
        len(vertices) > 1
        and np.linalg.norm(vertices[0] - vertices[-1]) < 1e-6
    ):
        vertices.pop()
    if len(vertices) < 3:
        raise ValueError("A polygon outline requires at least three vertices")

    merge_distance = max(14.0, 3.0 * stroke_width)
    merged = True
    while merged and len(vertices) > 3:
        merged = False
        for index in range(len(vertices)):
            next_index = (index + 1) % len(vertices)
            if (
                np.linalg.norm(vertices[index] - vertices[next_index])
                >= merge_distance
            ):
                continue
            previous = vertices[index - 1]
            following = vertices[(next_index + 1) % len(vertices)]
            intersection = _line_intersection(
                previous,
                vertices[index],
                vertices[next_index],
                following,
            )
            if intersection is None:
                intersection = (vertices[index] + vertices[next_index]) / 2
            vertices[index] = intersection
            vertices.pop(next_index)
            merged = True
            break

    edges: list[tuple[np.ndarray, np.ndarray]] = []
    for start, end in zip(vertices, vertices[1:] + vertices[:1]):
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length == 0:
            continue
        angle = math.degrees(math.atan2(direction[1], direction[0])) % 180
        if min(angle, 180 - angle) < 6:
            y = float((start[1] + end[1]) / 2)
            edges.append((np.array([start[0], y]), np.array([end[0], y])))
        elif abs(angle - 90) < 6:
            x = float((start[0] + end[0]) / 2)
            edges.append((np.array([x, start[1]]), np.array([x, end[1]])))
        else:
            edges.append((start, end))
    if len(edges) < 3:
        raise ValueError(
            "A polygon outline requires at least three distinct edges"
        )

    snapped: list[np.ndarray] = []
    for index in range(len(edges)):
        previous = edges[index - 1]
        current = edges[index]
        intersection = _line_intersection(
            previous[0], previous[1], current[0], current[1]
        )
        snapped.append(
            intersection if intersection is not None else vertices[index]
        )

    deduplicated: list[np.ndarray] = []
    for vertex in snapped:
        if (
            not deduplicated
            or np.linalg.norm(vertex - deduplicated[-1]) >= 1e-6
        ):
            deduplicated.append(vertex)
    if (
        len(deduplicated) > 1
        and np.linalg.norm(deduplicated[0] - deduplicated[-1]) < 1e-6
    ):
        deduplicated.pop()
    if len(deduplicated) < 3:
        raise ValueError("Snapping collapsed the polygon outline")
    return [(float(vertex[0]), float(vertex[1])) for vertex in deduplicated]


def _line_bounds(outline: PlateOutline) -> float:
    if outline.vertices:
        points = [_point(vertex) for vertex in outline.vertices]
    elif outline.center is not None and outline.radius is not None:
        center = _point(outline.center)
        points = [center - outline.radius, center + outline.radius]
    else:
        points = []
    if not points:
        return 0.0
    coordinates = np.vstack(points)
    return float(np.max(np.ptp(coordinates, axis=0)))


def _outline_intersections(
    start: np.ndarray, direction: np.ndarray, outline: PlateOutline
) -> list[np.ndarray]:
    intersections: list[np.ndarray] = []
    if outline.center is not None and outline.radius is not None:
        center = _point(outline.center)
        offset = start - center
        projection = float(offset @ direction)
        discriminant = projection**2 - (
            float(offset @ offset) - outline.radius**2
        )
        if discriminant >= 0:
            root = math.sqrt(discriminant)
            intersections.extend(
                [
                    start + direction * (-projection - root),
                    start + direction * (-projection + root),
                ]
            )
        return intersections

    vertices = [_point(vertex) for vertex in outline.vertices or []]
    for edge_start, edge_end in zip(vertices, vertices[1:] + vertices[:1]):
        edge = edge_end - edge_start
        denominator = float(
            direction[0] * edge[1] - direction[1] * edge[0]
        )
        if abs(denominator) < 1e-8:
            continue
        offset = edge_start - start
        line_parameter = float(
            (offset[0] * edge[1] - offset[1] * edge[0])
            / denominator
        )
        edge_parameter = float(
            (offset[0] * direction[1] - offset[1] * direction[0])
            / denominator
        )
        if 0 <= edge_parameter <= 1:
            intersections.append(start + direction * line_parameter)
    return intersections


def _snap_centerline(
    start: np.ndarray,
    end: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    direction = end - start
    length = float(np.linalg.norm(direction))
    angle = math.degrees(math.atan2(direction[1], direction[0])) % 180
    midpoint = (start + end) / 2
    if min(angle, 180 - angle) < 6:
        snapped_direction = np.array(
            [math.copysign(length, direction[0]), 0.0]
        )
        return (
            midpoint - snapped_direction / 2,
            midpoint + snapped_direction / 2,
        )
    if abs(angle - 90) < 6:
        snapped_direction = np.array(
            [0.0, math.copysign(length, direction[1])]
        )
        return (
            midpoint - snapped_direction / 2,
            midpoint + snapped_direction / 2,
        )
    return start, end


def _line_projection(
    point: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    direction = end - start
    length_squared = float(direction @ direction)
    if length_squared == 0:
        return start.copy(), float(np.linalg.norm(point - start)), 0.0
    parameter = float((point - start) @ direction / length_squared)
    projection = start + parameter * direction
    return projection, float(np.linalg.norm(point - projection)), parameter


def _angle_between(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
) -> float:
    first = first_end - first_start
    second = second_end - second_start
    first_length = float(np.linalg.norm(first))
    second_length = float(np.linalg.norm(second))
    cosine = abs(float(first @ second) / (first_length * second_length))
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


@dataclass
class _LineCandidate:
    start: np.ndarray
    end: np.ndarray
    length: float
    features: set[str]


def solve_sketch_ir(raw_data: RawGeometry, stroke_width: float) -> SketchIR:
    """Validate candidate centerlines and assemble the solved representation."""
    outline_circle = raw_data.get("outline_circle")
    raw_vertices = raw_data.get("outline_vertices")
    if outline_circle is not None:
        center = _point(outline_circle["center"])
        outline = PlateOutline(
            center=(float(center[0]), float(center[1])),
            radius=float(outline_circle["radius"]),
        )
    elif raw_vertices:
        outline = PlateOutline(
            vertices=_snap_polygon(raw_vertices, stroke_width)
        )
    else:
        raise ValueError("Raw geometry must contain an outline")

    holes = [
        Hole(
            id=str(item["id"]),
            center=tuple(map(float, _point(item["center"]))),
            radius=float(item["radius"]),
        )
        for item in raw_data.get("holes", [])
    ]
    features: list[tuple[str, np.ndarray, float]] = [
        (hole.id, _point(hole.center), hole.radius * 2) for hole in holes
    ]
    if outline.center is not None and outline.radius is not None:
        features.append(
            (
                "outline_circle",
                _point(outline.center),
                outline.radius * 2,
            )
        )

    tolerance = max(12.0, 3.0 * stroke_width)
    candidates: list[_LineCandidate] = []
    for item in raw_data.get("centerlines", []):
        start, end = _snap_centerline(
            _point(item["start"]),
            _point(item["end"]),
        )
        length = float(np.linalg.norm(end - start))
        if length == 0:
            continue
        associated: set[str] = set()
        for feature_id, center, diameter in features:
            _, distance, parameter = _line_projection(
                center, start, end
            )
            if (
                distance <= tolerance
                and 0 <= parameter <= 1
                and length >= 0.45 * diameter
            ):
                associated.add(feature_id)
        if associated:
            candidates.append(
                _LineCandidate(start, end, length, associated)
            )

    feature_centers = {
        feature_id: center for feature_id, center, _ in features
    }
    feature_counts = {feature_id: 0 for feature_id, _, _ in features}
    selected: set[int] = set()
    for feature_id, _, _ in features:
        slots = 2 - feature_counts[feature_id]
        if slots <= 0:
            continue
        available = [
            index
            for index, candidate in enumerate(candidates)
            if feature_id in candidate.features
            and index not in selected
            and all(
                feature_counts[associated_id] < 2
                for associated_id in candidate.features
            )
        ]
        if len(available) <= slots:
            chosen = available
        elif slots == 1:
            chosen = [
                max(available, key=lambda index: candidates[index].length)
            ]
        else:
            chosen_pair = min(
                combinations(available, 2),
                key=lambda pair: (
                    abs(
                        90
                        - _angle_between(
                            candidates[pair[0]].start,
                            candidates[pair[0]].end,
                            candidates[pair[1]].start,
                            candidates[pair[1]].end,
                        )
                    ),
                    -sum(candidates[index].length for index in pair),
                ),
            )
            chosen = list(chosen_pair)
        for index in chosen:
            selected.add(index)
            for associated_id in candidates[index].features:
                feature_counts[associated_id] += 1

    projected_centers: dict[str, np.ndarray] = {}
    for feature_id, center, _ in features:
        indexes = [
            index
            for index in selected
            if feature_id in candidates[index].features
        ]
        if not indexes:
            continue
        if len(indexes) == 2:
            intersection = _line_intersection(
                candidates[indexes[0]].start,
                candidates[indexes[0]].end,
                candidates[indexes[1]].start,
                candidates[indexes[1]].end,
            )
            if (
                intersection is not None
                and np.linalg.norm(intersection - center) <= 2 * tolerance
            ):
                projected_centers[feature_id] = intersection
                continue
        longest = max(indexes, key=lambda index: candidates[index].length)
        projection, _, _ = _line_projection(
            center,
            candidates[longest].start,
            candidates[longest].end,
        )
        projected_centers[feature_id] = projection

    adjusted_holes = [
        hole.model_copy(
            update={
                "center": tuple(
                    map(
                        float,
                        projected_centers.get(hole.id, _point(hole.center)),
                    )
                )
            }
        )
        for hole in holes
    ]
    adjusted_centers = {
        hole.id: _point(hole.center) for hole in adjusted_holes
    }
    hole_ids = {hole.id for hole in adjusted_holes}
    extension = max(12.0, 0.04 * _line_bounds(outline))
    centerlines: list[Centerline] = []
    for index in sorted(
        selected,
        key=lambda item: candidates[item].length,
        reverse=True,
    ):
        candidate = candidates[index]
        start = candidate.start.copy()
        end = candidate.end.copy()
        anchors = [
            adjusted_centers.get(feature_id, feature_centers[feature_id])
            for feature_id in candidate.features
            if feature_id in hole_ids
        ]
        if "outline_circle" in candidate.features:
            anchors.append(feature_centers["outline_circle"])
        if anchors:
            anchor = np.mean(anchors, axis=0)
            projection, _, _ = _line_projection(anchor, start, end)
            start += anchor - projection
            end += anchor - projection
        direction = end - start
        length = float(np.linalg.norm(direction))
        unit = direction / length
        boundary_points = _outline_intersections(start, unit, outline)
        projections = [0.0, float((end - start) @ unit)]
        projections.extend(
            float((point - start) @ unit) for point in boundary_points
        )
        extended_start = start + unit * (min(projections) - extension)
        extended_end = start + unit * (max(projections) + extension)
        through_hole_ids = sorted(set(candidate.features).intersection(hole_ids))
        centerlines.append(
            Centerline(
                start=tuple(map(float, extended_start)),
                end=tuple(map(float, extended_end)),
                through_hole_ids=through_hole_ids,
            )
        )
    return SketchIR(
        outline=outline,
        holes=adjusted_holes,
        centerlines=centerlines,
    )
