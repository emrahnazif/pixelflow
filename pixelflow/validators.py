import math

import numpy as np


# How much precision pixelflow keeps. Truncating pixel coordinates to whole
# numbers shifts every one of them toward zero, which reads as a systematic
# translation rather than as noise and costs ~1 mAP concentrated in the
# high-IoU bins and on small objects. Two decimals measures indistinguishable
# from full precision while keeping float32 artefacts like 10.699999809265137
# out of the JSON payload.
COORD_DECIMALS = 2
CONFIDENCE_DECIMALS = 3


def round_coord(value) -> float:
    """Round a finite pixel coordinate to `COORD_DECIMALS` places; raise `ValueError` on NaN/inf."""
    coord = float(value)
    if not math.isfinite(coord):
        raise ValueError(f"pixel coordinate must be finite, got {value!r}")
    return round(coord, COORD_DECIMALS)


def validate_bbox(bbox):
    """Validate and round a 4-element XYXY box with positive area, or return `None`."""
    # str/bytes are sequences too, but never a valid bbox.
    if isinstance(bbox, (str, bytes)):
        return None

    try:
        # Unpacking checks iterability and length in one step; round_coord
        # checks that each element is a finite number.
        x1, y1, x2, y2 = bbox
        x1, y1 = round_coord(x1), round_coord(y1)
        x2, y2 = round_coord(x2), round_coord(y2)
    except (TypeError, ValueError):
        return None

    # A box has to enclose pixels to describe an object. Inverted corners are the
    # dangerous case rather than the obvious one: they compute a positive area
    # from two negative sides, so they pass every size filter, while scoring zero
    # IoU against everything - a detection that inflates counts and that no
    # deduplication can ever remove.
    if x2 <= x1 or y2 <= y1:
        return None

    return [x1, y1, x2, y2]


def validate_polygon(points):
    """Normalize one `(N, 2)` polygon of finite points to `[[x, y], ...]` at `COORD_DECIMALS`, or `None`."""
    if points is None:
        return None

    try:
        points = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return None

    # A polygon is N points of (x, y). `size` rather than `ndim` alone catches
    # the vertexless (0, 2) array that ultralytics emits for an empty mask.
    if points.ndim != 2 or points.shape[1] != 2 or points.size == 0:
        return None
    if not np.isfinite(points).all():
        return None

    return points.round(COORD_DECIMALS).tolist()


def validate_segments(segments):
    """Normalize to a list of polygon parts `[[[x, y], ...], ...]`, or `None`.

    A single polygon `[[x, y], ...]` is wrapped as one part; invalid parts are dropped.
    """
    if segments is None or isinstance(segments, (str, bytes)):
        return None

    # A regular array is either one polygon (N, 2) or equal-length parts (P, N, 2).
    if isinstance(segments, np.ndarray):
        if segments.ndim == 2:
            parts = [segments]
        elif segments.ndim == 3:
            parts = list(segments)
        else:
            return None
    else:
        try:
            parts = list(segments)
        except TypeError:
            return None
        if not parts:
            return None
        # One polygon is a list of points, so its first element's first element is a number.
        # Looking that deep only, rather than at np.ndim(parts[0]), keeps a whole polygon
        # from being converted to an array just to count its dimensions.
        first = parts[0]
        try:
            is_point = first.ndim == 1 if isinstance(first, np.ndarray) else np.ndim(first[0]) == 0
        except (TypeError, IndexError, ValueError):
            return None
        if is_point:
            parts = [segments]

    polygons = [polygon for polygon in map(validate_polygon, parts) if polygon is not None]
    return polygons or None


def points_bbox(points) -> list:
    """The `[x1, y1, x2, y2]` box around `(x, y)` points (any `(N, 2)` array-like)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()]


def round_to_decimal(value, decimals: int = CONFIDENCE_DECIMALS):
    """Round `value` to `decimals` places, passing `None` through."""
    if value is not None:
        return round(float(value), decimals)
    return None
