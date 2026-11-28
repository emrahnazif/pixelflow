from typing import TYPE_CHECKING, Literal, Optional, Tuple, Union

if TYPE_CHECKING:
    from ..classifications import Classifications

import numpy as np

from ..colors import _get_color_for_prediction
from ._text import (
    FontSpec,
    _auto_text_color,
    _draw_lines,
    _draw_pill,
    _is_hershey,
    _measure_lines,
    _resolve_font_size,
)
from .utils import _caption_with_score, _get_adaptive_params


def classification(
    image: np.ndarray,
    classifications: "Classifications",
    top_k: int = 1,
    position: Literal["top_left", "top_right", "bottom_left", "bottom_right"] = "top_left",
    font_scale: Optional[float] = None,
    text_color: Optional[Tuple[int, int, int]] = None,
    bg_color: Optional[tuple] = None,
    padding: Optional[int] = None,
    font: FontSpec = "sans",
    font_size: Optional[int] = None,
) -> np.ndarray:
    """Draw the top-k classifications as a corner panel in-place and return `image`.

    Rows are ranked best-first; when `bg_color` is `None`, each row takes its class color.
    """
    rows = classifications.top_k(top_k)
    if len(rows) == 0:
        return image

    params = _get_adaptive_params(image)
    resolved_scale = params["font_scale"] if font_scale is None else font_scale
    if padding is None:
        padding = params["padding"]
    hershey_thickness = params["font_thickness"]
    resolved_size = _resolve_font_size(image, font, font_size=font_size, font_scale=font_scale)
    use_hershey = _is_hershey(font)

    entries, widths, heights = [], [], []
    for row in rows:
        caption = row.class_name or (str(row.class_id) if row.class_id is not None else None)
        text = _caption_with_score(caption, row.confidence)
        w, h, items = _measure_lines(
            [text],
            font=font,
            font_size=resolved_size,
            hershey_scale=resolved_scale,
            hershey_thickness=hershey_thickness,
        )
        entries.append((text, row, items))
        widths.append(w)
        heights.append(h)

    text_height = max(heights)
    pad_y = padding if use_hershey else max(2, padding // 2)
    row_height = text_height + 2 * pad_y
    panel_width = max(widths) + 2 * padding
    panel_height = row_height * len(entries)

    image_height, image_width = image.shape[:2]
    margin = params["margin"]
    x = margin if "left" in position else image_width - panel_width - margin
    y = margin if position.startswith("top") else image_height - panel_height - margin
    x, y = max(0, x), max(0, y)

    for index, (text, row, items) in enumerate(entries):
        row_top = y + index * row_height
        row_bg = bg_color if bg_color is not None else _get_color_for_prediction(row)
        row_fg = _auto_text_color(row_bg) if text_color is None else text_color
        _draw_pill(image, x, row_top, panel_width, row_height, bg_color=row_bg)
        _draw_lines(
            image,
            [text],
            items,
            x + padding,
            row_top + pad_y,
            color=row_fg,
            hershey_scale=resolved_scale,
            hershey_thickness=hershey_thickness,
        )

    return image
