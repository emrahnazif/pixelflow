from typing import Optional, Tuple
import cv2
import numpy as np
from .utils import _get_adaptive_params


def crossing(
    image: np.ndarray,
    crossing_line,
    thickness: Optional[int] = None,
    color: Optional[Tuple[int, int, int]] = None,
    text_thickness: Optional[int] = None,
    text_color: Optional[Tuple[int, int, int]] = None,
    text_scale: Optional[float] = None,
    text_offset: Optional[int] = None,
    text_padding: Optional[int] = None,
    custom_in_text: Optional[str] = None,
    custom_out_text: Optional[str] = None,
    display_in_count: bool = True,
    display_out_count: bool = True,
    display_text_box: bool = True,
    text_centered: bool = True,
) -> np.ndarray:
    """Draw a crossing line, endpoint markers, and in/out counts in-place and return `image`.

    Omitted sizing parameters adapt to image resolution; `color` defaults to
    `crossing_line.color` and `text_color` to white.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."

    # Get adaptive parameters
    params = _get_adaptive_params(image)
    
    # Use adaptive values if not specified
    if thickness is None:
        thickness = params['thickness']
    if text_thickness is None:
        text_thickness = params['font_thickness']
    if text_scale is None:
        text_scale = params['font_scale']
    if text_offset is None:
        text_offset = params['text_offset']
    if text_padding is None:
        text_padding = params['padding']
    
    # Get crossing color
    crossing_color = color if color else crossing_line.color
    
    # Get text color
    if text_color is None:
        text_color = (255, 255, 255)  # White text
    
    # Draw the crossing line
    start_point = tuple(map(int, crossing_line.start))
    end_point = tuple(map(int, crossing_line.end))
    cv2.line(image, start_point, end_point, crossing_color, thickness, cv2.LINE_AA)

    # Draw end point markers (scale with image size)
    marker_size = max(3, int(params['thickness'] * 2.5))
    cv2.circle(image, start_point, marker_size, text_color, -1, cv2.LINE_AA)
    cv2.circle(image, end_point, marker_size, text_color, -1, cv2.LINE_AA)
    
    # Calculate crossing line center for text placement
    center_x = (crossing_line.start[0] + crossing_line.end[0]) / 2
    center_y = (crossing_line.start[1] + crossing_line.end[1]) / 2
    
    # Prepare count texts
    in_text = custom_in_text if custom_in_text else "in"
    out_text = custom_out_text if custom_out_text else "out"
    
    texts = []
    if display_in_count:
        texts.append(f"{in_text}: {crossing_line.in_count}")
    if display_out_count:
        texts.append(f"{out_text}: {crossing_line.out_count}")
    
    # Draw text for each count
    for i, text in enumerate(texts):
        # Calculate text size
        text_size, _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, text_scale, text_thickness
        )
        text_width, text_height = text_size
        
        # Calculate text position
        if text_centered:
            text_x = int(center_x - text_width / 2)
        else:
            text_x = int(end_point[0] - text_width - text_padding)
        
        # Offset for multiple texts
        offset_y = text_offset * (i - len(texts) / 2 + 0.5)
        text_y = int(center_y + text_height / 2 + offset_y)
        
        # Draw text background if enabled
        if display_text_box:
            bg_x1 = text_x - text_padding
            bg_y1 = text_y - text_height - text_padding
            bg_x2 = text_x + text_width + text_padding
            bg_y2 = text_y + text_padding
            cv2.rectangle(image, (bg_x1, bg_y1), (bg_x2, bg_y2), crossing_color, -1)

        # Draw text
        cv2.putText(
            image, text, (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX, text_scale,
            text_color, text_thickness, cv2.LINE_AA
        )
    
    return image


def crossings(image: np.ndarray, crossings_manager, **kwargs) -> np.ndarray:
    """Draw all crossing lines managed by `crossings_manager`, forwarding `**kwargs` to `crossing()`."""
    for crossing_line in crossings_manager.crossings:
        image = crossing(image, crossing_line, **kwargs)
    return image