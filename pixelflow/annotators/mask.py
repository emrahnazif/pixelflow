from typing import List, Literal, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np
from ..colors import _get_color_for_prediction
from ._effects import _mask_roi_bounds


def mask(
    frame: np.ndarray,
    detections: 'Detections',
    opacity: float = 0.5,
    colors: Optional[List[tuple]] = None,
    color_by: Literal['class', 'track', 'instance'] = 'class',
) -> np.ndarray:
    """Overlay binary or polygon segmentation masks onto `frame` in-place and return it.

    Where masks overlap, the later detection wins and each masked pixel is blended once.
    Raises `ValueError` if a binary mask's `(H, W)` does not match `frame`.
    """
    height, width = frame.shape[:2]
    items = []  # (raster_or_polygon, (x1, y1, x2, y2), color) in drawing order

    for idx, result in enumerate(detections):
        if result.masks is None:
            continue

        color = _get_color_for_prediction(result, colors, color_by=color_by, index=idx)

        for mask_data in result.masks:
            if isinstance(mask_data, np.ndarray):
                if mask_data.shape[:2] != (height, width):
                    raise ValueError(
                        f"Mask dimensions {mask_data.shape[:2]} do not match frame dimensions {frame.shape[:2]}."
                    )
                bounds = _mask_roi_bounds(mask_data, result.bbox, height, width)
                if bounds is not None:
                    x1, y1, x2, y2 = bounds
                    items.append((mask_data[y1:y2, x1:x2].astype(bool, copy=False), bounds, color))

            elif isinstance(mask_data, list) and len(mask_data) > 0:
                points = np.asarray(mask_data, dtype=np.int32)
                if points.ndim == 2 and points.shape[1] == 2:
                    x1 = max(0, int(points[:, 0].min()))
                    y1 = max(0, int(points[:, 1].min()))
                    x2 = min(width, int(points[:, 0].max()) + 1)
                    y2 = min(height, int(points[:, 1].max()) + 1)
                    if x1 < x2 and y1 < y2:
                        items.append((points, (x1, y1, x2, y2), color))

    if opacity <= 0.0:
        return frame

    # Blend each cluster of overlapping masks once inside its own rectangle: later masks
    # win where they overlap, every pixel is blended once, and far-apart objects never
    # pull the empty frame between them into the blend.
    for (gx1, gy1, gx2, gy2), members in _overlap_groups([b for _, b, _ in items]):
        roi = frame[gy1:gy2, gx1:gx2]
        colored = roi if opacity >= 1.0 else roi.copy()
        for i in members:
            data, (x1, y1, x2, y2), color = items[i]
            if data.dtype == np.bool_:
                colored[y1 - gy1 : y2 - gy1, x1 - gx1 : x2 - gx1][data] = color
            else:
                cv2.fillPoly(colored, [(data - (gx1, gy1)).reshape((-1, 1, 2))], color)
        if opacity < 1.0:
            cv2.addWeighted(colored, opacity, roi, 1.0 - opacity, 0.0, dst=roi)

    return frame


def _overlap_groups(rects: List[Tuple[int, int, int, int]]) -> List[Tuple[Tuple[int, int, int, int], List[int]]]:
    """Merge overlapping `(x1, y1, x2, y2)` rects into `(union_rect, sorted_member_indices)` groups."""
    groups: List[Tuple[Tuple[int, int, int, int], List[int]]] = []
    for i, rect in enumerate(rects):
        members = [i]
        merged = True
        while merged:
            merged = False
            for g, (other, other_members) in enumerate(groups):
                if other[0] < rect[2] and rect[0] < other[2] and other[1] < rect[3] and rect[1] < other[3]:
                    rect = (
                        min(rect[0], other[0]),
                        min(rect[1], other[1]),
                        max(rect[2], other[2]),
                        max(rect[3], other[3]),
                    )
                    members += other_members
                    del groups[g]
                    merged = True
                    break
        groups.append((rect, sorted(members)))
    return groups
