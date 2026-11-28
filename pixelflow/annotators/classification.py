from typing import TYPE_CHECKING, Literal, Optional, Tuple, Union

if TYPE_CHECKING:
    from ..classifications import Classifications

import cv2
import numpy as np

from ..colors import _get_color_for_prediction
from .utils import _caption_with_score, _get_adaptive_params


def classification(
    image: np.ndarray,
    classifications: 'Classifications',
    top_k: int = 1,
    position: Literal['top_left', 'top_right', 'bottom_left', 'bottom_right'] = 'top_left',
    font_scale: Optional[float] = None,
    text_color: Union[tuple, str] = (255, 255, 255),
    bg_color: Optional[tuple] = None,
    padding: Optional[int] = None,
) -> np.ndarray:
    """Draw the top-k classifications as a corner panel in-place and return `image`.

    Rows are ranked best-first; when `bg_color` is `None`, each row takes its class color.
    """
    rows = classifications.top_k(top_k)
    if len(rows) == 0:
        return image

    params = _get_adaptive_params(image)
    if font_scale is None:
        font_scale = params['font_scale']
    if padding is None:
        padding = params['padding']
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_thickness = params['font_thickness']

    # Measure every row first: the panel is one block, so its width is set by the
    # widest line rather than by each row independently.
    entries, widths, heights = [], [], []
    for row in rows:
        caption = row.class_name or (str(row.class_id) if row.class_id is not None else None)
        text = _caption_with_score(caption, row.confidence)
        (width, height), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
        entries.append((text, row))
        widths.append(width)
        heights.append(height)

    # One height for every row. Measuring each row's own baseline left the text
    # jittering up and down inside a panel whose rows are all the same height.
    text_height = max(heights)
    row_height = text_height + 2 * padding
    panel_width = max(widths) + 2 * padding
    panel_height = row_height * len(entries)

    image_height, image_width = image.shape[:2]
    margin = params['margin']
    x = margin if 'left' in position else image_width - panel_width - margin
    y = margin if position.startswith('top') else image_height - panel_height - margin
    x, y = max(0, x), max(0, y)

    for index, (text, row) in enumerate(entries):
        row_top = y + index * row_height
        cv2.rectangle(
            image,
            (x, row_top),
            (x + panel_width, row_top + row_height),
            bg_color if bg_color is not None else _get_color_for_prediction(row),
            -1
        )
        cv2.putText(
            image,
            text,
            (x + padding, row_top + padding + text_height),
            font,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA
        )

    return image
