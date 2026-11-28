from typing import Literal, Optional, Tuple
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
    count_position: Literal["center", "top", "bottom"] = "center",
    draw_filled: bool = True,
    draw_border: bool = True,
    font: FontSpec = "sans",
    font_size: Optional[int] = None,
) -> np.ndarray:
    """Draw all zones in `zone_manager` onto `image` in-place and return it.

    Omitted sizing parameters adapt to image resolution; `text_color` defaults to
    white and `text_bg_color` to black.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."

    if zone_manager is None or not hasattr(zone_manager, "zones"):
        return image

    params = _get_adaptive_params(image)
    if border_thickness is None:
        border_thickness = params["thickness"]
    resolved_scale = params["font_scale"] if font_scale is None else font_scale
    if font_thickness is None:
        font_thickness = params["font_thickness"]
    resolved_size = _resolve_font_size(image, font, font_size=font_size, font_scale=font_scale)
    use_hershey = _is_hershey(font)

    if text_color is None:
        text_color = (255, 255, 255)
    if text_bg_color is None:
        text_bg_color = (0, 0, 0)

    img_h, img_w = image.shape[:2]

    for zone in zone_manager.zones:
        points = np.array(zone.polygon.exterior.coords[:-1], dtype=np.int32)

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

        if draw_border:
            cv2.polylines(image, [points], True, zone.color, border_thickness, cv2.LINE_AA)

        labels = []
        if show_names:
            labels.append(zone.name)
        if show_counts:
            count_text = f"Count: {zone.current_count}"
            if hasattr(zone, "total_entered") and zone.total_entered > 0:
                count_text += f" (Total: {zone.total_entered})"
            labels.append(count_text)

        if labels:
            centroid = zone.polygon.centroid
            text_x = int(centroid.x)
            text_y = int(centroid.y)

            if count_position == "top":
                text_y = int(np.min(points[:, 1])) + 30
            elif count_position == "bottom":
                text_y = int(np.max(points[:, 1])) - 30

            pad_x = params["padding"]
            pad_y = params["padding"] if use_hershey else max(3, params["padding"] // 2)
            y_offset = 0
            for label_text in labels:
                tw, th, items = _measure_lines(
                    [label_text],
                    font=font,
                    font_size=resolved_size,
                    hershey_scale=resolved_scale,
                    hershey_thickness=font_thickness,
                )
                pill_w = tw + 2 * pad_x
                pill_h = th + 2 * pad_y
                pill_x = text_x - pill_w // 2
                pill_y = text_y + y_offset - pill_h // 2

                if text_bg_opacity > 0:
                    _draw_pill(
                        image,
                        pill_x,
                        pill_y,
                        pill_w,
                        pill_h,
                        bg_color=text_bg_color,
                        opacity=text_bg_opacity,
                        radius=4,
                    )

                _draw_lines(
                    image,
                    [label_text],
                    items,
                    pill_x + pad_x,
                    pill_y + pad_y,
                    color=text_color,
                    hershey_scale=resolved_scale,
                    hershey_thickness=font_thickness,
                )

                y_offset += pill_h + 6

    return image
