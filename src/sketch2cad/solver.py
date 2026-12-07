"""Resolve raw sketch geometry into a validated intermediate representation."""

import math

import numpy as np

from .contracts import Centerline, Hole, PlateOutline, SketchIR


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

    merge_distance = max(12.0, 3.0 * stroke_width)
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


def _project_point(
    point: np.ndarray, start: np.ndarray, end: np.ndarray
) -> tuple[np.ndarray, float]:
    direction = end - start
    length_squared = float(direction @ direction)
    if length_squared == 0:
        return start.copy(), float(np.linalg.norm(point - start))
    parameter = float(
        np.clip((point - start) @ direction / length_squared, 0, 1)
    )
    projection = start + parameter * direction
    return projection, float(np.linalg.norm(point - projection))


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


def solve_sketch_ir(raw_data: dict, stroke_width: float) -> SketchIR:
    """Snap detected geometry and return a validated SketchIR."""
    outline_circle = raw_data.get("outline_circle")
    raw_vertices = raw_data.get("outline_vertices")
    if outline_circle is not None:
        center = _point(outline_circle["center"])
        outline = PlateOutline(
            center=(float(center[0]), float(center[1])),
            radius=float(outline_circle["radius"]),
        )
    elif raw_vertices:
        vertices = _snap_polygon(raw_vertices, stroke_width)
        outline = PlateOutline(vertices=vertices)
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
    raw_lines = raw_data.get("centerlines", [])
    association_tolerance = max(10.0, 2.5 * stroke_width)
    line_arrays: list[tuple[np.ndarray, np.ndarray]] = []
    for item in raw_lines:
        start = _point(item["start"])
        end = _point(item["end"])
        if np.linalg.norm(end - start) > 0:
            line_arrays.append((start, end))

    feature_centers = [(hole.id, _point(hole.center)) for hole in holes]
    if outline.center is not None:
        feature_centers.append(("outline_circle", _point(outline.center)))

    associated_ids: list[list[str]] = [[] for _ in line_arrays]
    line_anchors: list[list[np.ndarray]] = [[] for _ in line_arrays]
    projected_centers: dict[str, tuple[np.ndarray, float]] = {}
    for feature_id, center in feature_centers:
        nearby: list[tuple[float, int, np.ndarray]] = []
        for line_index, (start, end) in enumerate(line_arrays):
            projection, distance = _project_point(center, start, end)
            if distance < association_tolerance:
                nearby.append((distance, line_index, projection))
        if not nearby:
            continue
        nearest = min(nearby, key=lambda item: item[0])
        projected_centers[feature_id] = (nearest[2], nearest[0])
        for _, line_index, _ in nearby:
            if feature_id != "outline_circle":
                associated_ids[line_index].append(feature_id)
            else:
                line_anchors[line_index].append(center)

    adjusted_holes = [
        hole.model_copy(
            update={
                "center": tuple(
                    map(
                        float,
                        projected_centers.get(
                            hole.id, (_point(hole.center), 0)
                        )[0],
                    )
                )
            }
        )
        for hole in holes
    ]
    hole_ids = {hole.id for hole in adjusted_holes}
    bounding_size = _line_bounds(outline)
    extension = max(10.0, 0.04 * bounding_size)
    centerlines: list[Centerline] = []
    for line_index, (start, end) in enumerate(line_arrays):
        if line_anchors[line_index]:
            anchor_projection, _ = _project_point(
                line_anchors[line_index][0], start, end
            )
            shift = line_anchors[line_index][0] - anchor_projection
            start = start + shift
            end = end + shift
        direction = end - start
        length = float(np.linalg.norm(direction))
        angle = math.degrees(math.atan2(direction[1], direction[0])) % 180
        midpoint = (start + end) / 2
        if min(angle, 180 - angle) < 6:
            direction = np.array([math.copysign(length, direction[0]), 0.0])
            start = midpoint - direction / 2
            end = midpoint + direction / 2
        elif abs(angle - 90) < 6:
            direction = np.array([0.0, math.copysign(length, direction[1])])
            start = midpoint - direction / 2
            end = midpoint + direction / 2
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
        through_hole_ids = sorted(
            set(associated_ids[line_index]).intersection(hole_ids)
        )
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
