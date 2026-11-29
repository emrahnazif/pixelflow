"""Cached TrueType sprite renderer and ROI-bounded pill/frosted-glass compositing."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .utils import _get_adaptive_params

_FONTS_DIR = Path(__file__).resolve().parent / "fonts"

# Built-in font key -> (filename, variable-font axis targets, visual size multiplier)
_BUNDLED_FONTS = {
    "sans": ("sans.ttf", {"Weight": 600.0}, 1.0),
    "mono": ("mono.ttf", {"Weight": 500.0}, 0.92),
    "condensed": ("condensed.ttf", None, 1.12),
    "cyber": ("cyber.ttf", {"Weight": 600.0}, 1.0),
    "playful": ("playful.ttf", {"Weight": 600.0}, 1.02),
    "pixel": ("pixel.ttf", None, 0.62),
    "comic": ("comic.ttf", None, 1.18),
}

AVAILABLE_FONTS: Tuple[str, ...] = tuple(_BUNDLED_FONTS.keys())

FontSpec = Union[str, Path]


def _normalize_font_key(font: FontSpec) -> str:
    if isinstance(font, Path):
        return str(font)
    if not isinstance(font, str) or not font:
        raise ValueError(f"font must be a built-in name or path to a .ttf/.otf file, got {font!r}")
    return font


def _is_hershey(font: FontSpec) -> bool:
    return isinstance(font, str) and font.lower() == "hershey"


def _visual_scale(font_key: str) -> float:
    entry = _BUNDLED_FONTS.get(font_key.lower())
    return entry[2] if entry is not None else 1.0


def _resolve_font_size(
    image: np.ndarray,
    font: FontSpec,
    font_size: Optional[int] = None,
    font_scale: Optional[float] = None,
) -> int:
    if font_size is not None:
        return max(6, int(round(font_size)))
    key = _normalize_font_key(font)
    scale = font_scale if font_scale is not None else _get_adaptive_params(image)["font_scale"]
    return max(8, int(round(scale * 28.0 * _visual_scale(key))))


@lru_cache(maxsize=128)
def _load_truetype(font_key: str, size: int) -> ImageFont.FreeTypeFont:
    lower = font_key.lower()
    entry = _BUNDLED_FONTS.get(lower)
    if entry is not None:
        path = _FONTS_DIR / entry[0]
        axis_targets = entry[1]
    else:
        path = Path(font_key)
        axis_targets = None
        if not path.is_file():
            raise FileNotFoundError(
                f"Font {font_key!r} not found. Use one of {AVAILABLE_FONTS}, 'hershey', "
                "or a valid .ttf/.otf file path."
            )

    ttf = ImageFont.truetype(str(path), size=size)
    if axis_targets:
        try:
            axes = ttf.get_variation_axes()
            values = []
            for axis in axes:
                name = axis["name"].decode("utf-8", errors="ignore")
                if name in axis_targets:
                    target = axis_targets[name]
                    values.append(max(axis["minimum"], min(axis["maximum"], target)))
                else:
                    values.append(axis["default"])
            if values:
                ttf.set_variation_by_axes(values)
        except (AttributeError, OSError, ValueError):
            pass
    return ttf


@lru_cache(maxsize=2048)
def _render_line_sprite(text: str, font_key: str, size: int) -> Tuple[np.ndarray, int, int]:
    """Return `(alpha_mask_uint8, width, height)` for a single line of TrueType text."""
    ttf = _load_truetype(font_key, size)
    ascent, descent = ttf.getmetrics()
    line_height = max(1, ascent + descent)

    if not text:
        return np.zeros((line_height, 1), dtype=np.uint8), 1, line_height

    left, top, right, bottom = ttf.getbbox(text)
    pad_left = max(0, -left)
    pad_top = max(0, -top)
    width = max(1, right + pad_left + 1)
    height = max(line_height, bottom + pad_top + 1)

    canvas = Image.new("L", (width, height), 0)
    ImageDraw.Draw(canvas).text((pad_left, pad_top), text, fill=255, font=ttf)
    mask = np.asarray(canvas, dtype=np.uint8)
    mask.setflags(write=False)
    return mask, width, height


@lru_cache(maxsize=512)
def _rounded_rect_mask(width: int, height: int, radius: int) -> np.ndarray:
    """Return an anti-aliased `(height, width)` `uint8` mask for a rounded rectangle."""
    r = max(0, min(radius, width // 2, height // 2))
    if r == 0:
        mask = np.full((height, width), 255, dtype=np.uint8)
        mask.setflags(write=False)
        return mask

    # 2x supersampled rasterization via Pillow gives crisp anti-aliased pill edges.
    canvas = Image.new("L", (width * 2, height * 2), 0)
    ImageDraw.Draw(canvas).rounded_rectangle(
        (0, 0, width * 2 - 1, height * 2 - 1),
        radius=r * 2,
        fill=255,
    )
    mask = cv2.resize(np.asarray(canvas, dtype=np.uint8), (width, height), interpolation=cv2.INTER_AREA)
    mask.setflags(write=False)
    return mask


def _auto_text_color(bg_color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    r, g, b = bg_color[:3]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return (20, 20, 24) if luminance > 165.0 else (255, 255, 255)


def _alpha_blend_solid(
    roi: np.ndarray,
    color: Tuple[int, int, int],
    alpha_u8: np.ndarray,
) -> None:
    """Blend solid RGB `color` onto `roi` in-place using a `(H, W)` uint8 alpha mask."""
    a = alpha_u8[:, :, None].astype(np.uint16)
    inv = 255 - a
    fg = np.array(color[:3], dtype=np.uint16).reshape(1, 1, 3)
    # Exact /255 integer approximation: (x + 128 + ((x + 128) >> 8)) >> 8
    blended = fg * a + roi.astype(np.uint16) * inv + 128
    roi[:] = ((blended + (blended >> 8)) >> 8).astype(np.uint8)


def _draw_pill(
    image: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    bg_color: Tuple[int, int, int],
    opacity: float = 1.0,
    radius: int = 0,
    blur_bg: bool = False,
) -> None:
    """Draw a sharp or rounded pill onto `image` in-place, strictly within its clipped ROI."""
    img_h, img_w = image.shape[:2]
    rx1 = max(0, x)
    ry1 = max(0, y)
    rx2 = min(img_w, x + width)
    ry2 = min(img_h, y + height)
    if rx1 >= rx2 or ry1 >= ry2:
        return

    opacity = max(0.0, min(1.0, float(opacity)))
    if opacity <= 0.0 and not blur_bg:
        return

    roi = image[ry1:ry2, rx1:rx2]
    mx1, my1 = rx1 - x, ry1 - y
    mx2, my2 = mx1 + (rx2 - rx1), my1 + (ry2 - ry1)

    if opacity >= 1.0 and not blur_bg:
        bg = bg_color[:3]
        r = max(0, min(radius, width // 2, height // 2))
        # Opaque sharp rectangle: one OpenCV fill.
        if r == 0:
            cv2.rectangle(image, (rx1, ry1), (rx2 - 1, ry2 - 1), bg, -1)
            return
        # Unclipped opaque rounded pill: fill the interior with OpenCV and alpha-blend
        # only the four r x r corners.
        if (rx1, ry1, rx2, ry2) == (x, y, x + width, y + height):
            if height > 2 * r:
                cv2.rectangle(image, (x, y + r), (x + width - 1, y + height - r - 1), bg, -1)
            if width > 2 * r:
                cv2.rectangle(image, (x + r, y), (x + width - r - 1, y + height - 1), bg, -1)
            corners = _rounded_rect_mask(2 * r, 2 * r, r)
            x2, y2 = x + width - r, y + height - r
            _alpha_blend_solid(image[y : y + r, x : x + r], bg, corners[:r, :r])
            _alpha_blend_solid(image[y : y + r, x2 : x2 + r], bg, corners[:r, r:])
            _alpha_blend_solid(image[y2 : y2 + r, x : x + r], bg, corners[r:, :r])
            _alpha_blend_solid(image[y2 : y2 + r, x2 : x2 + r], bg, corners[r:, r:])
            return

    shape_mask = _rounded_rect_mask(width, height, radius)[my1:my2, mx1:mx2] if radius > 0 else None

    if blur_bg:
        rh, rw = roi.shape[:2]
        small = cv2.resize(roi, (max(1, rw // 2), max(1, rh // 2)), interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(small, (9, 9), 0, dst=small)
        frosted = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)
        if opacity > 0.0:
            fill = np.empty_like(frosted)
            fill[:] = bg_color[:3]
            cv2.addWeighted(fill, opacity, frosted, 1.0 - opacity, 0.0, dst=frosted)
        if shape_mask is None:
            roi[:] = frosted
        else:
            a = shape_mask[:, :, None].astype(np.uint16)
            inv = 255 - a
            blended = frosted.astype(np.uint16) * a + roi.astype(np.uint16) * inv + 128
            roi[:] = ((blended + (blended >> 8)) >> 8).astype(np.uint8)
        return

    if shape_mask is None:
        fill = np.empty_like(roi)
        fill[:] = bg_color[:3]
        cv2.addWeighted(fill, opacity, roi, 1.0 - opacity, 0.0, dst=roi)
    else:
        if opacity < 1.0:
            alpha = ((shape_mask.astype(np.uint16) * int(round(opacity * 255))) >> 8).astype(np.uint8)
        else:
            alpha = shape_mask
        _alpha_blend_solid(roi, bg_color, alpha)


def _blit_text_sprite(
    image: np.ndarray,
    sprite: np.ndarray,
    x: int,
    y: int,
    color: Tuple[int, int, int],
) -> None:
    """Alpha-blend a cached `uint8` text sprite onto `image` at `(x, y)` in-place."""
    sh, sw = sprite.shape
    img_h, img_w = image.shape[:2]
    rx1 = max(0, x)
    ry1 = max(0, y)
    rx2 = min(img_w, x + sw)
    ry2 = min(img_h, y + sh)
    if rx1 >= rx2 or ry1 >= ry2:
        return

    sx1, sy1 = rx1 - x, ry1 - y
    sx2, sy2 = sx1 + (rx2 - rx1), sy1 + (ry2 - ry1)
    _alpha_blend_solid(image[ry1:ry2, rx1:rx2], color, sprite[sy1:sy2, sx1:sx2])


def _measure_lines(
    lines: List[str],
    font: FontSpec,
    font_size: int,
    line_spacing: int = 2,
    hershey_scale: float = 0.6,
    hershey_thickness: int = 1,
) -> Tuple[int, int, List[Tuple[Optional[np.ndarray], int, int]]]:
    """Measure `lines` and prepare cached sprites (or OpenCV metrics for `'hershey'`)."""
    items: List[Tuple[Optional[np.ndarray], int, int]] = []
    max_w = 0
    total_h = 0

    if _is_hershey(font):
        for line in lines:
            (w, h), _ = cv2.getTextSize(
                line if line else " ",
                cv2.FONT_HERSHEY_SIMPLEX,
                hershey_scale,
                hershey_thickness,
            )
            items.append((None, w, h))
            max_w = max(max_w, w)
            total_h += h
    else:
        key = _normalize_font_key(font)
        for line in lines:
            sprite, w, h = _render_line_sprite(line, key, font_size)
            items.append((sprite, w, h))
            max_w = max(max_w, w)
            total_h += h

    if len(lines) > 1:
        total_h += line_spacing * (len(lines) - 1)
    return max_w, total_h, items


def _draw_lines(
    image: np.ndarray,
    lines: List[str],
    items: List[Tuple[Optional[np.ndarray], int, int]],
    x: int,
    y: int,
    color: Tuple[int, int, int],
    line_spacing: int = 2,
    hershey_scale: float = 0.6,
    hershey_thickness: int = 1,
) -> None:
    """Draw measured `lines` starting at top-left `(x, y)` onto `image` in-place."""
    cur_y = y
    for line, (sprite, _, lh) in zip(lines, items):
        if line:
            if sprite is not None:
                _blit_text_sprite(image, sprite, x, cur_y, color)
            else:
                cv2.putText(
                    image,
                    line,
                    (x, cur_y + lh),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    hershey_scale,
                    color,
                    hershey_thickness,
                    cv2.LINE_AA,
                )
        cur_y += lh + line_spacing
