from typing import Optional, Tuple
import cv2
import numpy as np
from ._text import (
    FontSpec,
    _draw_lines,
    _draw_pill,
    _is_hershey,
    _measure_lines,
    _resolve_font_size,
)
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
    font: FontSpec = "sans",
    font_size: Optional[int] = None,
) -> np.ndarray:
    """Draw a crossing line, endpoint markers, and in/out counts in-place and return `image`.

    Omitted sizing parameters adapt to image resolution; `color` defaults to
    `crossing_line.color` and `text_color` to white.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."

    params = _get_adaptive_params(image)

    if thickness is None:
        thickness = params["thickness"]
    if text_thickness is None:
        text_thickness = params["font_thickness"]
    resolved_scale = params["font_scale"] if text_scale is None else text_scale
    if text_offset is None:
        text_offset = params["text_offset"]
    if text_padding is None:
        text_padding = params["padding"]

    resolved_size = _resolve_font_size(image, font, font_size=font_size, font_scale=text_scale)
    use_hershey = _is_hershey(font)
    crossing_color = color if color else crossing_line.color

    if text_color is None:
        text_color = (255, 255, 255)

    start_point = tuple(map(int, crossing_line.start))
    end_point = tuple(map(int, crossing_line.end))
    cv2.line(image, start_point, end_point, crossing_color, thickness, cv2.LINE_AA)

    marker_size = max(3, int(params["thickness"] * 2.5))
    cv2.circle(image, start_point, marker_size, text_color, -1, cv2.LINE_AA)
    cv2.circle(image, end_point, marker_size, text_color, -1, cv2.LINE_AA)

    center_x = (crossing_line.start[0] + crossing_line.end[0]) / 2
    center_y = (crossing_line.start[1] + crossing_line.end[1]) / 2

    in_text = custom_in_text if custom_in_text else "in"
    out_text = custom_out_text if custom_out_text else "out"

    texts = []
    if display_in_count:
        texts.append(f"{in_text}: {crossing_line.in_count}")
    if display_out_count:
        texts.append(f"{out_text}: {crossing_line.out_count}")

    pad_y = text_padding if use_hershey else max(3, text_padding // 2)

    for i, text in enumerate(texts):
        tw, th, items = _measure_lines(
            [text],
            font=font,
            font_size=resolved_size,
            hershey_scale=resolved_scale,
            hershey_thickness=text_thickness,
        )
        pill_w = tw + 2 * text_padding
        pill_h = th + 2 * pad_y

        if text_centered:
            pill_x = int(center_x - pill_w / 2)
        else:
            pill_x = int(end_point[0] - pill_w)

        offset_y = text_offset * (i - len(texts) / 2 + 0.5)
        pill_y = int(center_y - pill_h / 2 + offset_y)

        if display_text_box:
            _draw_pill(image, pill_x, pill_y, pill_w, pill_h, bg_color=crossing_color, radius=4)

        _draw_lines(
            image,
            [text],
            items,
            pill_x + text_padding,
            pill_y + pad_y,
            color=text_color,
            hershey_scale=resolved_scale,
            hershey_thickness=text_thickness,
        )

    return image


def crossings(image: np.ndarray, crossings_manager, **kwargs) -> np.ndarray:
    """Draw all crossing lines managed by `crossings_manager`, forwarding `**kwargs` to `crossing()`."""
    for crossing_line in crossings_manager.crossings:
        image = crossing(image, crossing_line, **kwargs)
    return image
