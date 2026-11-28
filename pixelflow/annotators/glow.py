from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple, Union

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np

from ..colors import _get_color_for_prediction
from ._effects import (
    _composite_glow_canvas,
    _core_highlight,
    _extract_contours,
    _make_glow_canvas,
)
from .utils import _get_adaptive_params


def _draw_unmerged_to_bloom(
    small: np.ndarray,
    scale: int,
    small_thick: int,
    kind: str,
    geoms: List[np.ndarray],
    color: Tuple[int, int, int],
) -> None:
    if kind == "box":
        (x1, y1), (x2, y2) = geoms[0]
        cv2.rectangle(
            small,
            (x1 // scale, y1 // scale),
            (x2 // scale, y2 // scale),
            color,
            small_thick,
            cv2.LINE_AA,
        )
    else:
        scaled_polys = [(pts // scale).reshape((-1, 1, 2)) for pts in geoms]
        cv2.polylines(
            small, scaled_polys, isClosed=True, color=color, thickness=small_thick, lineType=cv2.LINE_AA
        )


def _draw_unmerged_core(
    image: np.ndarray,
    thickness: int,
    kind: str,
    geoms: List[np.ndarray],
    color: Tuple[int, int, int],
) -> None:
    inner_thick = max(1, thickness // 2)
    filament = _core_highlight(color, mix=0.55)
    if kind == "box":
        (x1, y1), (x2, y2) = geoms[0]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        cv2.rectangle(image, (x1, y1), (x2, y2), filament, inner_thick, cv2.LINE_AA)
    else:
        polys = [pts.reshape((-1, 1, 2)) for pts in geoms]
        cv2.polylines(image, polys, isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
        cv2.polylines(image, polys, isClosed=True, color=filament, thickness=inner_thick, lineType=cv2.LINE_AA)


def _merge_group(
    image: np.ndarray,
    group_items: List[Tuple[str, List[np.ndarray], Tuple[int, int, int]]],
    small: np.ndarray,
    scale: int,
    radius: int,
    thickness: int,
    merge_distance: int,
) -> Optional[Tuple[List[np.ndarray], Optional[Tuple[int, int, int]], Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]]:
    """Compute metaball-merged contours for one class group and paint its bloom into `small`."""
    h, w = image.shape[:2]
    sh, sw = small.shape[:2]
    mscale = 2 if min(h, w) >= 128 else 1
    mh, mw = max(1, (h + mscale - 1) // mscale), max(1, (w + mscale - 1) // mscale)

    first_color = group_items[0][2][:3]
    uniform_color = all(c[:3] == first_color for _, _, c in group_items)

    filled = np.zeros((mh, mw), dtype=np.uint8)
    color_src = None if uniform_color else np.zeros((mh, mw, 3), dtype=np.uint8)

    for kind, geoms, color in group_items:
        if kind == "box":
            (x1, y1), (x2, y2) = geoms[0]
            p1 = (x1 // mscale, y1 // mscale)
            p2 = (x2 // mscale, y2 // mscale)
            cv2.rectangle(filled, p1, p2, 255, -1)
            if color_src is not None:
                cv2.rectangle(color_src, p1, p2, color[:3], -1)
        else:
            scaled = [(pts // mscale).reshape((-1, 1, 2)) for pts in geoms]
            cv2.fillPoly(filled, scaled, 255)
            if color_src is not None:
                cv2.fillPoly(color_src, scaled, color[:3])

    if not filled.any():
        return None

    # Quarter-res metaball scalar field: gaps <= merge_distance sum past threshold and bridge
    # organically, while np.maximum preserves crisp thin limbs without shrinking.
    w_small = cv2.resize(filled, (sw, sh), interpolation=cv2.INTER_AREA)
    k_merge = max(5, int(round(merge_distance / scale * 2.4)) | 1)
    field_small = cv2.GaussianBlur(w_small, (k_merge, k_merge), 0)
    field = cv2.resize(field_small, (mw, mh), interpolation=cv2.INTER_LINEAR)
    merged = np.maximum(filled, np.where(field >= 118, np.uint8(255), np.uint8(0)))
    k_smooth = max(3, int(round(max(3.0, merge_distance / mscale * 0.45))) | 1)
    merged = (cv2.GaussianBlur(merged, (k_smooth, k_smooth), 0) >= 128).astype(np.uint8) * 255

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    ratio = mscale / scale
    small_thick = max(2, int(round((thickness + 2) / scale)))
    scaled_cnts = [np.round(c * ratio).astype(np.int32) for c in contours]
    full_cnts = [(c * mscale).astype(np.int32) for c in contours]

    # Fast path when every object in the class shares one color (e.g. color_by='class'):
    # skip building a color field and draw polylines directly.
    if uniform_color:
        cv2.polylines(
            small, scaled_cnts, isClosed=True, color=first_color,
            thickness=small_thick, lineType=cv2.LINE_AA,
        )
        return full_cnts, first_color, None, None

    # Normalized quarter-res color field smoothly transitions different track/instance colors
    # across the liquid bridge.
    c_small = cv2.resize(color_src, (sw, sh), interpolation=cv2.INTER_AREA)
    k_col = max(5, int(round(max(merge_distance, radius) / scale * 2.5)) | 1)
    c_blur = cv2.GaussianBlur(c_small, (k_col, k_col), 0).astype(np.float32)
    w_blur = (
        field_small.astype(np.float32)
        if k_col == k_merge
        else cv2.GaussianBlur(w_small, (k_col, k_col), 0).astype(np.float32)
    )
    valid_w = np.maximum(w_blur, 1.0)[:, :, None]
    color_field = np.clip(c_blur * (255.0 / valid_w), 0.0, 255.0).astype(np.uint8)

    stroke_small = np.zeros((sh, sw), dtype=np.uint8)
    cv2.polylines(stroke_small, scaled_cnts, isClosed=True, color=255, thickness=small_thick, lineType=cv2.LINE_AA)
    group_bloom = cv2.multiply(
        color_field,
        cv2.cvtColor(stroke_small, cv2.COLOR_GRAY2RGB),
        scale=1.0 / 255.0,
    )
    cv2.add(small, group_bloom, dst=small)

    bx, by, bw, bh = cv2.boundingRect(merged)
    pad = thickness + 4
    bbox = (
        max(0, bx * mscale - pad),
        max(0, by * mscale - pad),
        min(w, (bx + bw) * mscale + pad),
        min(h, (by + bh) * mscale + pad),
    )
    return full_cnts, None, bbox, color_field


def _draw_merged_core(
    image: np.ndarray,
    full_cnts: List[np.ndarray],
    bbox: Tuple[int, int, int, int],
    color_field: np.ndarray,
    scale: int,
    thickness: int,
) -> None:
    fx0, fy0, fx1, fy1 = bbox
    if fx0 >= fx1 or fy0 >= fy1:
        return
    sh, sw = color_field.shape[:2]
    rh, rw = fy1 - fy0, fx1 - fx0
    local_cnts = [c - np.array([[[fx0, fy0]]], dtype=np.int32) for c in full_cnts]

    outer_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.polylines(outer_mask, local_cnts, isClosed=True, color=255, thickness=thickness, lineType=cv2.LINE_AA)

    sx0 = max(0, fx0 // scale)
    sy0 = max(0, fy0 // scale)
    sx1 = min(sw, (fx1 + scale - 1) // scale)
    sy1 = min(sh, (fy1 + scale - 1) // scale)
    roi_color = cv2.resize(
        color_field[sy0:sy1, sx0:sx1], (rw, rh), interpolation=cv2.INTER_LINEAR
    )

    inner_thick = max(1, thickness // 2)
    inner_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.polylines(inner_mask, local_cnts, isClosed=True, color=255, thickness=inner_thick, lineType=cv2.LINE_AA)
    boost = cv2.cvtColor(cv2.convertScaleAbs(inner_mask, alpha=0.55), cv2.COLOR_GRAY2RGB)
    stroke_color = cv2.add(roi_color, boost)

    roi = image[fy0:fy1, fx0:fx1]
    a3 = cv2.cvtColor(outer_mask, cv2.COLOR_GRAY2RGB)
    inv3 = cv2.bitwise_not(a3)
    fg_p = cv2.multiply(stroke_color, a3, scale=1.0 / 255.0)
    bg_p = cv2.multiply(roi, inv3, scale=1.0 / 255.0)
    cv2.add(fg_p, bg_p, dst=roi)


def glow(
    image: np.ndarray,
    detections: "Detections",
    shape: Literal["auto", "box", "polygon", "mask"] = "auto",
    radius: int = 18,
    intensity: float = 0.9,
    thickness: Optional[int] = None,
    core: bool = True,
    merge: Union[bool, int] = False,
    colors: Optional[List[tuple]] = None,
    palette: str = "default",
    color_by: Literal["class", "track", "instance"] = "class",
) -> np.ndarray:
    """Draw an additive outer neon glow around each detection in-place and return `image`.

    `shape='auto'` follows `segments`, then `masks`, else `bbox`. Set `merge=True` (or a
    pixel distance) to fuse nearby same-class objects into one continuous metaball outline
    with smooth color bridging as their glows approach.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."

    if len(detections) == 0:
        return image

    if shape not in ("auto", "box", "polygon", "mask"):
        raise ValueError(f"shape must be 'auto', 'box', 'polygon', or 'mask', got {shape!r}")

    if thickness is None:
        thickness = _get_adaptive_params(image)["thickness"]
    thickness = max(1, int(thickness))

    h, w = image.shape[:2]

    draw_items = []
    for idx, det in enumerate(detections):
        kind, geoms = _extract_contours(det, shape, (h, w))
        if not geoms:
            continue
        color = _get_color_for_prediction(det, colors, palette=palette, color_by=color_by, index=idx)
        cls_key = det.class_id if det.class_id is not None else det.class_name
        draw_items.append((cls_key, kind, geoms, color))

    if not draw_items:
        return image

    small, scale = _make_glow_canvas(image)
    small_thick = max(2, int(round((thickness + 2) / scale)))
    merge_px = radius if merge is True else (0 if merge is False else max(0, int(merge)))

    if merge_px > 0:
        groups: Dict[Any, List[Tuple[str, List[np.ndarray], Tuple[int, int, int]]]] = defaultdict(list)
        for cls_key, kind, geoms, color in draw_items:
            groups[cls_key].append((kind, geoms, color))

        merged_cores = []
        single_cores = []
        for group_items in groups.values():
            if len(group_items) == 1:
                kind, geoms, color = group_items[0]
                _draw_unmerged_to_bloom(small, scale, small_thick, kind, geoms, color)
                single_cores.append((kind, geoms, color))
            else:
                res = _merge_group(
                    image, group_items, small, scale, radius=radius,
                    thickness=thickness, merge_distance=merge_px,
                )
                if res is not None:
                    merged_cores.append(res)

        _composite_glow_canvas(image, small, scale, radius=radius, intensity=intensity)

        if core:
            inner_thick = max(1, thickness // 2)
            for kind, geoms, color in single_cores:
                _draw_unmerged_core(image, thickness, kind, geoms, color)
            for full_cnts, single_color, bbox, color_field in merged_cores:
                if single_color is not None:
                    filament = _core_highlight(single_color, mix=0.55)
                    cv2.polylines(image, full_cnts, isClosed=True, color=single_color, thickness=thickness, lineType=cv2.LINE_AA)
                    cv2.polylines(image, full_cnts, isClosed=True, color=filament, thickness=inner_thick, lineType=cv2.LINE_AA)
                else:
                    _draw_merged_core(image, full_cnts, bbox, color_field, scale, thickness)

        return image

    for _, kind, geoms, color in draw_items:
        _draw_unmerged_to_bloom(small, scale, small_thick, kind, geoms, color)

    _composite_glow_canvas(image, small, scale, radius=radius, intensity=intensity)

    if core:
        for _, kind, geoms, color in draw_items:
            _draw_unmerged_core(image, thickness, kind, geoms, color)

    return image
