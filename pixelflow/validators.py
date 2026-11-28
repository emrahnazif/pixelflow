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


def validate_segments(segments):
    """Normalize a single `(N, 2)` polygon of finite points to `[[x, y], ...]` at `COORD_DECIMALS`, or `None`."""
    if segments is None:
        return None

    try:
        points = np.asarray(segments, dtype=float)
    except (TypeError, ValueError):
        return None

    # A polygon is N points of (x, y). `size` rather than `ndim` alone catches
    # the vertexless (0, 2) array that ultralytics emits for an empty mask.
    if points.ndim != 2 or points.shape[1] != 2 or points.size == 0:
        return None
    if not np.isfinite(points).all():
        return None

    return points.round(COORD_DECIMALS).tolist()


def round_to_decimal(value, decimals: int = CONFIDENCE_DECIMALS):
    """Round `value` to `decimals` places, passing `None` through."""
    if value is not None:
        return round(float(value), decimals)
    return None
