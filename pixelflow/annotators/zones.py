from typing import Literal, Optional, Tuple
import cv2
import numpy as np
from .utils import _get_adaptive_params


def zones(
    image: np.ndarray,
    zone_manager,
    opacity: float = 0.3,
    border_thickness: Optional[int] = None,
    show_counts: bool = True,
    show_names: bool = True,
    font_scale: Optional[float] = None,
    font_thickness: Optional[int] = None,
    text_color: Optional[Tuple[int, int, int]] = None,
    text_bg_color: Optional[Tuple[int, int, int]] = None,
    text_bg_opacity: float = 0.7,
    count_position: Literal['center', 'top', 'bottom'] = 'center',
    draw_filled: bool = True,
    draw_border: bool = True,
) -> np.ndarray:
    """Draw all zones in `zone_manager` onto `image` in-place and return it.

    Omitted sizing parameters adapt to image resolution; `text_color` defaults to
    white and `text_bg_color` to black.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."
    
    if zone_manager is None or not hasattr(zone_manager, 'zones'):
        return image
    
    # Import colors locally to avoid circular dependency
    from ..colors import PASTEL_PALETTE
    
    # Get adaptive parameters
    params = _get_adaptive_params(image)
    
    # Use adaptive values if not specified
    if border_thickness is None:
        border_thickness = params['thickness']
    if font_scale is None:
        font_scale = params['font_scale']
    if font_thickness is None:
        font_thickness = params['font_thickness']
    
    # Get default colors if not specified
    if text_color is None:
        text_color = (255, 255, 255)  # White text
    if text_bg_color is None:
        text_bg_color = (0, 0, 0)  # Black background
    
    img_h, img_w = image.shape[:2]

    for zone in zone_manager.zones:
        # Convert Shapely polygon to numpy array of points
        points = np.array(zone.polygon.exterior.coords[:-1], dtype=np.int32)

        # Draw filled zone inside its clipped bounding ROI (no full-frame copy)
        if draw_filled and opacity > 0 and len(points) > 0:
            rx1 = max(0, int(points[:, 0].min()))
            ry1 = max(0, int(points[:, 1].min()))
            rx2 = min(img_w, int(points[:, 0].max()) + 1)
            ry2 = min(img_h, int(points[:, 1].max()) + 1)
            if rx1 < rx2 and ry1 < ry2:
                roi = image[ry1:ry2, rx1:rx2]
                zone_overlay = roi.copy()
                cv2.fillPoly(zone_overlay, [points - (rx1, ry1)], zone.color)
                cv2.addWeighted(zone_overlay, opacity, roi, 1 - opacity, 0, roi)

        # Draw zone border if enabled
        if draw_border:
            cv2.polylines(image, [points], True, zone.color, border_thickness, cv2.LINE_AA)

        # Prepare text labels
        labels = []
        if show_names:
            labels.append(zone.name)
        if show_counts:
            count_text = f"Count: {zone.current_count}"
            if hasattr(zone, 'total_entered') and zone.total_entered > 0:
                count_text += f" (Total: {zone.total_entered})"
            labels.append(count_text)

        # Draw text if we have labels
        if labels:
            # Calculate text position based on zone centroid
            centroid = zone.polygon.centroid
            text_x = int(centroid.x)
            text_y = int(centroid.y)

            # Adjust position based on count_position parameter
            if count_position == 'top':
                min_y = np.min(points[:, 1])
                text_y = min_y + 30
            elif count_position == 'bottom':
                max_y = np.max(points[:, 1])
                text_y = max_y - 30

            # Draw each label line
            y_offset = 0
            for label in labels:
                font = cv2.FONT_HERSHEY_SIMPLEX
                text_size, baseline = cv2.getTextSize(label, font, font_scale, font_thickness)

                label_x = text_x - text_size[0] // 2
                label_y = text_y + y_offset

                # Draw semi-transparent text background inside its ROI
                if text_bg_opacity > 0:
                    bg_padding = params['padding']
                    bx1 = max(0, label_x - bg_padding)
                    by1 = max(0, label_y - text_size[1] - bg_padding)
                    bx2 = min(img_w, label_x + text_size[0] + bg_padding + 1)
                    by2 = min(img_h, label_y + baseline + bg_padding + 1)
                    if bx1 < bx2 and by1 < by2:
                        bg_roi = image[by1:by2, bx1:bx2]
                        bg_fill = np.empty_like(bg_roi)
                        bg_fill[:] = text_bg_color
                        cv2.addWeighted(bg_fill, text_bg_opacity, bg_roi, 1 - text_bg_opacity, 0, bg_roi)

                # Draw text
                cv2.putText(
                    image,
                    label,
                    (label_x, label_y),
                    font,
                    font_scale,
                    text_color,
                    font_thickness,
                    cv2.LINE_AA
                )

                y_offset += text_size[1] + baseline + 10  # Space between lines

    return image