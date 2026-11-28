from typing import List, Literal, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np
from ..colors import _get_color_for_prediction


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
    # Every step works inside each mask's bounding rectangle, not the whole frame: an
    # object usually covers a small part of the frame, and full-frame boolean indexing
    # per mask was the cost (about 7 ms per mask at 1080p).
    height, width = frame.shape[:2]
    overlay = np.zeros_like(frame, dtype=np.uint8)
    has_mask = np.zeros((height, width), dtype=bool)
    rects = []  # (y0, y1, x0, x1) of each drawn mask

    # Draw all masks to the overlay; where masks overlap, the later one's colour wins
    for idx, result in enumerate(detections):
        if result.masks is None:
            continue

        color = _get_color_for_prediction(result, colors, color_by=color_by, index=idx)

        for mask_data in result.masks:
            local = None  # the mask inside its rectangle

            if isinstance(mask_data, np.ndarray):
                # Binary mask format
                if mask_data.shape[:2] != (height, width):
                    raise ValueError(f"Mask dimensions {mask_data.shape[:2]} do not match frame dimensions {frame.shape[:2]}.")
                binary_mask = mask_data if mask_data.dtype == bool else mask_data.astype(bool)
                x, y, w, h = cv2.boundingRect(np.ascontiguousarray(binary_mask).view(np.uint8))
                if w and h:
                    local = binary_mask[y:y + h, x:x + w]

            elif isinstance(mask_data, list) and len(mask_data) > 0:
                # Polygon format - rasterise into a canvas the size of its rectangle
                points = np.array(mask_data, dtype=np.int32)
                if len(points.shape) == 2 and points.shape[1] == 2:
                    x = int(np.clip(points[:, 0].min(), 0, width))
                    y = int(np.clip(points[:, 1].min(), 0, height))
                    w = int(np.clip(points[:, 0].max() + 1, 0, width)) - x
                    h = int(np.clip(points[:, 1].max() + 1, 0, height)) - y
                    if w > 0 and h > 0:
                        canvas = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillPoly(canvas, [(points - (x, y)).reshape((-1, 1, 2))], 1)
                        local = canvas.astype(bool)

            if local is not None:
                overlay[y:y + h, x:x + w][local] = color
                has_mask[y:y + h, x:x + w] |= local
                rects.append((y, y + h, x, x + w))

    # Blend rectangle by rectangle. Clearing has_mask after each one keeps a pixel
    # shared by overlapping rectangles from being blended twice, so every masked pixel
    # is blended once, from the original frame and the final overlay.
    for y0, y1, x0, x1 in rects:
        region = frame[y0:y1, x0:x1]
        hit = has_mask[y0:y1, x0:x1]
        if not hit.any():
            continue
        if opacity >= 1.0:
            # Direct copy for full opacity
            region[hit] = overlay[y0:y1, x0:x1][hit]
        else:
            blended = cv2.addWeighted(region, 1 - opacity, overlay[y0:y1, x0:x1], opacity, 0)
            region[hit] = blended[hit]
        hit[:] = False

    return frame