from pathlib import Path
from typing import TYPE_CHECKING, List, Literal, Optional, Tuple, Union

if TYPE_CHECKING:
    from ..detections import Detections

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


def _anchor_xy(
    x1: int, y1: int, x2: int, y2: int, rect_w: int, rect_h: int, position: str
) -> Tuple[int, int]:
    if position == "inside_top_left":
        return x1 + 2, y1 + 2

    if position.startswith("top"):
        ly = y1 - rect_h
    elif position.startswith("bottom"):
        ly = y2
    else:
        ly = y1 + (y2 - y1 - rect_h) // 2

    if "left" in position:
        lx = x1
    elif "right" in position:
        lx = x2 - rect_w
    else:
        lx = x1 + (x2 - x1 - rect_w) // 2

    return lx, ly


def _overlap_area(rect: Tuple[int, int, int, int], placed: List[Tuple[int, int, int, int]]) -> int:
    x1, y1, x2, y2 = rect
    total = 0
    for px1, py1, px2, py2 in placed:
        ix = min(x2, px2) - max(x1, px1)
        if ix <= 0:
            continue
        iy = min(y2, py2) - max(y1, py1)
        if iy > 0:
            total += ix * iy
    return total


def _pick_smart_position(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    rect_w: int,
    rect_h: int,
    position: str,
    img_w: int,
    img_h: int,
    placed: List[Tuple[int, int, int, int]],
) -> Tuple[int, int]:
    max_x = max(0, img_w - rect_w)
    max_y = max(0, img_h - rect_h)

    anchors = [
        position,
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
        "top_center",
        "bottom_center",
        "inside_top_left",
    ]
    candidates: List[Tuple[int, int]] = []
    seen = set()

    def _add(cx: int, cy: int) -> None:
        cx = max(0, min(cx, max_x))
        cy = max(0, min(cy, max_y))
        if (cx, cy) not in seen:
            seen.add((cx, cy))
            candidates.append((cx, cy))

    for anchor in anchors:
        _add(*_anchor_xy(x1, y1, x2, y2, rect_w, rect_h, anchor))

    # Add small vertical nudges from the preferred position for tight crowds.
    pref_x, pref_y = candidates[0]
    step = rect_h + 2
    _add(pref_x, pref_y - step)
    _add(pref_x, pref_y + step)
    _add(pref_x, pref_y - 2 * step)

    best_xy = candidates[0]
    best_overlap = None
    for cx, cy in candidates:
        area = _overlap_area((cx, cy, cx + rect_w, cy + rect_h), placed)
        if area == 0:
            return cx, cy
        if best_overlap is None or area < best_overlap:
            best_overlap = area
            best_xy = (cx, cy)
    return best_xy


def label(
    image: np.ndarray,
    detections: "Detections",
    texts: Optional[Union[str, List[str]]] = None,
    position: str = "top_left",
    font_scale: Optional[float] = None,
    padding: int = 6,
    line_spacing: int = 2,
    bg_color: Optional[Union[tuple, str]] = None,
    text_color: Optional[tuple] = None,
    colors: Optional[List[tuple]] = None,
    palette: str = "default",
    color_by: Literal["class", "track", "instance"] = "class",
    font: FontSpec = "sans",
    font_size: Optional[int] = None,
    border_radius: int = 4,
    bg_opacity: Optional[float] = None,
    blur_bg: bool = False,
    smart_position: bool = False,
) -> np.ndarray:
    """Draw TrueType text labels next to each detection box in-place, clamped inside `image`.

    `texts` may be `None` (auto caption+score), a `str.format` template, or a list.
    `font` accepts built-in names (`AVAILABLE_FONTS`), `'hershey'`, or a `.ttf`/`.otf` path;
    `text_color=None` auto-contrasts against `bg_color`, and `smart_position=True` avoids label overlap.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."

    if len(detections) == 0:
        return image

    params = _get_adaptive_params(image)
    if font_scale is None:
        resolved_scale = params["font_scale"]
        hershey_thickness = params["font_thickness"]
    else:
        resolved_scale = font_scale
        hershey_thickness = max(1, int(round(font_scale * 2)))

    use_hershey = _is_hershey(font)
    resolved_size = 0 if use_hershey else _resolve_font_size(image, font, font_size=font_size, font_scale=font_scale)
    resolved_opacity = (0.55 if blur_bg else 1.0) if bg_opacity is None else bg_opacity

    if texts is None:
        texts = []
        for detection in detections:
            caption = getattr(detection, "text", None) or getattr(detection, "class_name", None)
            texts.append(_caption_with_score(caption, getattr(detection, "confidence", None)))
    elif isinstance(texts, str):
        template = texts
        texts = []
        for detection in detections:
            context = {
                "class_name": getattr(detection, "class_name", "Unknown"),
                "text": getattr(detection, "text", None) or "",
                "confidence": getattr(detection, "confidence", 0.0),
                "class_id": getattr(detection, "class_id", -1),
                "tracker_id": getattr(detection, "tracker_id", ""),
                "bbox": getattr(detection, "bbox", None),
            }
            try:
                formatted_text = template.format(**context)
            except (KeyError, ValueError):
                formatted_text = template
            texts.append(formatted_text)

    img_h, img_w = image.shape[:2]
    pad_x = padding
    # TrueType line metrics already include ascent/descent headroom; keep pills vertically tight.
    pad_top = padding + 2 if use_hershey else max(2, padding // 2)
    pad_bottom = padding if use_hershey else max(2, padding // 2)
    placed: List[Tuple[int, int, int, int]] = []

    for idx, (detection, text) in enumerate(zip(detections, texts)):
        if not text:
            continue

        bbox = detection.bbox
        if bbox is None:
            continue

        x1, y1, x2, y2 = map(int, bbox)

        lines = text.split("\n")
        max_width, total_text_height, items = _measure_lines(
            lines,
            font=font,
            font_size=resolved_size,
            line_spacing=line_spacing,
            hershey_scale=resolved_scale,
            hershey_thickness=hershey_thickness,
        )

        rect_width = max_width + 2 * pad_x
        rect_height = total_text_height + pad_top + pad_bottom

        if smart_position:
            label_x, label_y = _pick_smart_position(
                x1, y1, x2, y2, rect_width, rect_height, position, img_w, img_h, placed
            )
            placed.append((label_x, label_y, label_x + rect_width, label_y + rect_height))
        else:
            label_x, label_y = _anchor_xy(x1, y1, x2, y2, rect_width, rect_height, position)
            label_x = max(0, min(label_x, max(0, img_w - rect_width)))
            label_y = max(0, min(label_y, max(0, img_h - rect_height)))

        if bg_color is None:
            bg_color_final = _get_color_for_prediction(
                detection, colors, palette=palette, color_by=color_by, index=idx
            )
        else:
            bg_color_final = bg_color

        resolved_text_color = (
            _auto_text_color(bg_color_final) if text_color is None else text_color
        )

        _draw_pill(
            image,
            label_x,
            label_y,
            rect_width,
            rect_height,
            bg_color=bg_color_final,
            opacity=resolved_opacity,
            radius=border_radius,
            blur_bg=blur_bg,
        )

        _draw_lines(
            image,
            lines,
            items,
            label_x + pad_x,
            label_y + pad_top,
            color=resolved_text_color,
            line_spacing=line_spacing,
            hershey_scale=resolved_scale,
            hershey_thickness=hershey_thickness,
        )

    return image
