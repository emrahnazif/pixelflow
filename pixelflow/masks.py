"""Raster-to-polygon conversion on pixel-corner coordinates (pixel `(r, c)` spans `[c, c+1] x [r, r+1]`)."""

import cv2
import numpy as np

from pixelflow.validators import validate_polygon

__all__ = ["mask_to_polygon", "simplify_polygon"]


def _trace_outline(region: np.ndarray) -> np.ndarray:
    height, width = region.shape

    # Each pixel becomes a 3x3 block on a (2H+1, 2W+1) grid: its centre at an
    # odd/odd position, dilated out to its own corners. Neighbouring pixels share
    # the grid points on their common edge, so the filled shape is the region's
    # true footprint and its border passes through real pixel corners.
    grid = np.zeros((2 * height + 1, 2 * width + 1), dtype=np.uint8)
    grid[1::2, 1::2] = region
    grid = cv2.dilate(grid, np.ones((3, 3), dtype=np.uint8))

    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = max(contours, key=len)[:, 0, :]

    # OpenCV's border follower steps diagonally across a concave corner, from one
    # edge midpoint to the next, because the corner itself has no background among
    # its four neighbours. Every diagonal step is such a cut.
    following = np.roll(points, -1, axis=0)
    diagonal = np.abs(following - points).sum(axis=1) == 2
    start, end = points[diagonal], following[diagonal]
    # Each midpoint has one even coordinate; the corner takes the even one of each.
    corners = np.where(start % 2 == 0, start, end)
    return np.insert(points, np.nonzero(diagonal)[0] + 1, corners, axis=0)


def _simplify_outline(outline: np.ndarray, epsilon: float) -> np.ndarray:
    xs, ys = outline[:, 0], outline[:, 1]

    def extreme(primary, secondary):
        # First along one axis, ties broken along the other.
        candidates = np.flatnonzero(primary == primary.min())
        return int(candidates[np.argmin(secondary[candidates])])

    # Each side is a straight run of points; taking the end of the run rather than
    # any point on it pins a real corner, so a rectangle keeps exactly four.
    anchors = sorted([
        extreme(xs, ys),    # leftmost, then topmost
        extreme(ys, -xs),   # topmost, then rightmost
        extreme(-xs, -ys),  # rightmost, then bottommost
        extreme(-ys, xs),   # bottommost, then leftmost
    ])

    arcs = []
    for start, end in zip(anchors, anchors[1:] + [anchors[0] + len(outline)]):
        # Both end anchors included; the last arc wraps round to the first anchor.
        arc = outline.take(np.arange(start, end + 1), axis=0, mode="wrap")
        # An open curve keeps both end points; the last one opens the next arc.
        arcs.append(cv2.approxPolyDP(arc.reshape(-1, 1, 2), epsilon, False)[:-1, 0, :])
    return np.concatenate(arcs)


def mask_to_polygon(mask, tolerance: float = 1.5):
    """Trace a 2D mask's largest 4-connected region along pixel corners into `[[x, y], ...]` (or `None` if empty).

    Simplifies with Douglas-Peucker within `tolerance` px while pinning extreme vertices so the bbox stays exact.
    """
    polygons = trace_regions(mask, tolerance, largest_only=True)
    return polygons[0] if polygons else None


def decode_rle(rle) -> np.ndarray:
    """Decode a COCO RLE dict (`size` [height, width], `counts` as a list or compressed string) to a bool mask.

    Raises `ValueError` describing what is wrong with a malformed RLE.
    """
    try:
        height, width = (int(v) for v in rle["size"])
        counts = rle["counts"]
    except (KeyError, TypeError, ValueError):
        raise ValueError("RLE needs 'size' [height, width] and 'counts'") from None
    if isinstance(counts, (str, bytes)):
        counts = _rle_from_string(counts.decode() if isinstance(counts, bytes) else counts)
    counts = np.asarray(counts, dtype=np.int64)
    if counts.sum() != height * width:
        raise ValueError(f"RLE counts cover {int(counts.sum())} pixels, but size {height}x{width} "
                         f"has {height * width}")
    # Runs alternate background, foreground, ... and walk the image column by column.
    values = np.arange(len(counts)) % 2 == 1
    return np.repeat(values, counts).reshape((height, width), order="F")


def _rle_from_string(text: str) -> np.ndarray:
    """Decode the compressed RLE string of pycocotools (a LEB128-like run encoding).

    Vectorised: masks arrive per frame from Falcon Perception, and a character-at-a-time
    loop was most of the decode time on a full-HD mask.
    """
    chars = np.frombuffer(text.encode("ascii"), dtype=np.uint8).astype(np.int64) - 48
    if chars.size == 0:
        return chars
    if chars[-1] & 0x20:
        raise ValueError("RLE counts string is truncated (its last character continues a number)")
    # Each number is 5-bit groups, least significant first; 0x20 marks "more groups follow".
    ends = np.flatnonzero((chars & 0x20) == 0)
    starts = np.concatenate(([0], ends[:-1] + 1))
    lengths = ends - starts + 1
    shifts = 5 * (np.arange(chars.size) - np.repeat(starts, lengths))
    counts = np.add.reduceat((chars & 0x1F) << shifts, starts)
    # 0x10 in the last group is the sign bit.
    negative = (chars[ends] & 0x10) != 0
    counts[negative] -= np.left_shift(1, 5 * lengths[negative])
    # From the third run on, each count is stored as the difference from the count two before.
    counts[2::2] = np.cumsum(counts[2::2])
    counts[1::2] = np.cumsum(counts[1::2])
    return counts


def encode_rle(mask: np.ndarray) -> dict:
    """Encode a 2D mask as uncompressed COCO RLE: `{"size": [height, width], "counts": [...]}`."""
    flat = np.asarray(mask, dtype=bool).ravel(order="F")
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], changes, [flat.size]))).tolist()
    if flat.size and flat[0]:
        counts = [0] + counts  # runs always start with background
    return {"size": list(mask.shape), "counts": counts}


def select_rasters(masks, shape=None):
    """The 2D raster masks in `masks` of `shape` (default: the first raster's shape)."""
    rasters = [m for m in masks or () if isinstance(m, np.ndarray) and m.ndim == 2]
    if shape is None and rasters:
        shape = rasters[0].shape
    return [m for m in rasters if m.shape == tuple(shape)]


def merge_rasters(masks, shape=None):
    """OR the rasters `select_rasters` picks into one 2D mask, or `None` when there are none."""
    rasters = select_rasters(masks, shape)
    return np.logical_or.reduce(rasters) if rasters else None


def trace_regions(mask, tolerance: float = 1.5, largest_only: bool = False):
    """Trace each 4-connected region of a 2D mask into a polygon, largest first (`[]` if empty)."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2D (H, W), got shape {mask.shape}")
    if tolerance < 0:
        raise ValueError(f"tolerance must be >= 0, got {tolerance}")

    if mask.dtype != np.bool_:
        mask = mask != 0
    # A boolean array is already the 0/1 bytes OpenCV wants, so view it, don't copy it.
    binary = np.ascontiguousarray(mask).view(np.uint8)

    # Crop to the occupied part of the frame before anything else: an object is
    # usually a small part of the image, and every later step costs by the pixel.
    left, top, width, height = cv2.boundingRect(binary)
    if width == 0:
        return []
    binary = binary[top:top + height, left:left + width]

    # Label 0 is the background, so the regions start at 1.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    # Stable sort, so equal-area regions keep OpenCV's raster order.
    order = 1 + np.argsort(-stats[1:count, cv2.CC_STAT_AREA], kind="stable")
    if largest_only:
        order = order[:1]

    polygons = []
    for label in order:
        x, y, w, h = (int(v) for v in stats[label, :4])
        region = (labels[y:y + h, x:x + w] == label).astype(np.uint8)
        outline = _simplify_outline(_trace_outline(region), 2.0 * tolerance)  # doubled, like the points
        polygon = validate_polygon(outline / 2.0 + (left + x, top + y))
        if polygon is not None:
            polygons.append(polygon)
    return polygons


def simplify_polygon(polygon_points, tolerance: float = 2.0, preserve_topology: bool = True):
    """Simplify a polygon with Douglas-Peucker (`tolerance` in px) and return unclosed `[[x, y], ...]`.

    `preserve_topology` is accepted for backwards compatibility and ignored.
    """
    points = np.asarray(polygon_points, dtype=np.float32).reshape(-1, 2)
    if len(points) > 1 and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if len(points) > 3:
        # Douglas-Peucker only ever drops vertices, so the survivors are the caller's
        # own points; validate_polygon rounds the float32 artefacts back out of them.
        points = cv2.approxPolyDP(points.reshape(-1, 1, 2), float(tolerance), True)[:, 0, :]
    return validate_polygon(points)


def shift_masks(masks, dx, dy, canvas_shape=None):
    """Offset polygon masks by `(dx, dy)` and paste raster masks onto a `canvas_shape` `(H, W)` canvas."""
    if masks is None:
        return None
    shifted = []
    for mask in masks:
        if isinstance(mask, np.ndarray) and canvas_shape is not None:
            canvas = np.zeros(tuple(canvas_shape[:2]), dtype=mask.dtype)
            x0, y0 = round(dx), round(dy)
            height, width = mask.shape[:2]
            # Part of the mask that lands on the canvas, in mask and canvas coordinates.
            src_x, src_y = max(0, -x0), max(0, -y0)
            dst_x, dst_y = max(0, x0), max(0, y0)
            w = min(width - src_x, canvas.shape[1] - dst_x)
            h = min(height - src_y, canvas.shape[0] - dst_y)
            if w > 0 and h > 0:
                canvas[dst_y:dst_y + h, dst_x:dst_x + w] = mask[src_y:src_y + h, src_x:src_x + w]
            shifted.append(canvas)
        elif isinstance(mask, list):
            shifted.append([[x + dx, y + dy] for x, y in mask])
        else:
            shifted.append(mask)
    return shifted
