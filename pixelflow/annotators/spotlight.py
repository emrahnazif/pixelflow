from typing import TYPE_CHECKING, Literal, Optional

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np

from ._effects import _choose_bloom_scale, _extract_contours, _mask_roi_bounds


def _tone_background(src: np.ndarray, dim: float, desaturate: float) -> np.ndarray:
    keep = 1.0 - dim
    if desaturate > 0.0:
        gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
        gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return cv2.addWeighted(src, (1.0 - desaturate) * keep, gray3, desaturate * keep, 0.0)
    if dim > 0.0:
        return cv2.convertScaleAbs(src, alpha=keep, beta=0.0)
    return src.copy()


def _make_background(image: np.ndarray, dim: float, desaturate: float, blur: int) -> np.ndarray:
    h, w = image.shape[:2]
    if blur > 0:
        scale = _choose_bloom_scale(h, w)
        sh, sw = max(1, h // scale), max(1, w // scale)
        small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
        k = max(3, int(round(blur / scale * 2.0)) | 1)
        cv2.GaussianBlur(small, (k, k), 0, dst=small)
        toned = _tone_background(small, dim, desaturate)
        return cv2.resize(toned, (w, h), interpolation=cv2.INTER_LINEAR)
    return _tone_background(image, dim, desaturate)


def spotlight(
    image: np.ndarray,
    detections: "Detections",
    dim: float = 0.55,
    desaturate: float = 0.0,
    blur: int = 0,
    shape: Literal["auto", "box", "polygon", "mask"] = "auto",
    padding: int = 0,
    feather: int = 0,
) -> np.ndarray:
    """Dim, desaturate, or blur the background while keeping detections bright in-place.

    `shape='auto'` keeps `segments`, then `masks`, else `bbox` un-dimmed. When `detections`
    is empty, the background treatment is applied across the whole frame to prevent flashes.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."

    if shape not in ("auto", "box", "polygon", "mask"):
        raise ValueError(f"shape must be 'auto', 'box', 'polygon', or 'mask', got {shape!r}")

    dim = max(0.0, min(1.0, float(dim)))
    desaturate = max(0.0, min(1.0, float(desaturate)))
    blur = max(0, int(blur))
    padding = max(0, int(padding))
    feather = max(0, int(feather))

    if dim <= 0.0 and desaturate <= 0.0 and blur <= 0:
        return image

    bg = _make_background(image, dim, desaturate, blur)
    if len(detections) == 0:
        image[:] = bg
        return image

    h, w = image.shape[:2]
    fg = np.zeros((h, w), dtype=np.uint8)
    has_poly = False
    has_any = False

    for det in detections:
        # Fast path for raster masks when shape asks for mask or auto without segments.
        if shape in ("auto", "mask") and not (shape == "auto" and det.segments) and det.masks:
            drew_raster = False
            for m in det.masks:
                if isinstance(m, np.ndarray) and m.ndim == 2 and m.shape[:2] == (h, w):
                    bounds = _mask_roi_bounds(m, det.bbox, h, w)
                    if bounds is not None:
                        rx1, ry1, rx2, ry2 = bounds
                        fg[ry1:ry2, rx1:rx2][m[ry1:ry2, rx1:rx2].astype(bool, copy=False)] = 255
                    drew_raster = True
                    has_poly = True
                    has_any = True
                elif isinstance(m, list) and len(m) >= 3:
                    pts = np.asarray(m, dtype=np.int32)
                    if pts.ndim == 2 and pts.shape[1] == 2:
                        cv2.fillPoly(fg, [pts.reshape((-1, 1, 2))], 255)
                        drew_raster = True
                        has_poly = True
                        has_any = True
            if drew_raster or shape == "mask":
                continue

        kind, geoms = _extract_contours(det, shape, (h, w))
        if not geoms:
            continue
        has_any = True
        if kind == "box":
            (x1, y1), (x2, y2) = geoms[0]
            cv2.rectangle(
                fg,
                (max(0, x1 - padding), max(0, y1 - padding)),
                (min(w - 1, x2 + padding), min(h - 1, y2 + padding)),
                255,
                -1,
            )
        else:
            has_poly = True
            polys = [pts.reshape((-1, 1, 2)) for pts in geoms]
            cv2.fillPoly(fg, polys, 255)

    if not has_any:
        image[:] = bg
        return image

    if padding > 0 and has_poly:
        # Dilate polygon/mask cutouts efficiently at half-res when padding is large.
        if padding >= 4 and min(h, w) >= 128:
            sh, sw = max(1, h // 2), max(1, w // 2)
            small_fg = cv2.resize(fg, (sw, sh), interpolation=cv2.INTER_NEAREST)
            k = max(3, int(round(padding)) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            small_fg = cv2.dilate(small_fg, kernel)
            fg = cv2.resize(small_fg, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            k = max(3, (padding * 2 + 1))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            fg = cv2.dilate(fg, kernel)

    if feather <= 0:
        cv2.copyTo(bg, cv2.bitwise_not(fg), image)
        return image

    # Soft feathered transition: blur mask at reduced resolution, then blend in pure OpenCV SIMD.
    if min(h, w) >= 256:
        sh, sw = max(1, h // 4), max(1, w // 4)
        small_fg = cv2.resize(fg, (sw, sh), interpolation=cv2.INTER_AREA)
        k = max(3, int(round(feather / 2.0)) | 1)
        cv2.GaussianBlur(small_fg, (k, k), 0, dst=small_fg)
        alpha = cv2.resize(small_fg, (w, h), interpolation=cv2.INTER_LINEAR)
    elif min(h, w) >= 64:
        sh, sw = max(1, h // 2), max(1, w // 2)
        small_fg = cv2.resize(fg, (sw, sh), interpolation=cv2.INTER_AREA)
        k = max(3, int(round(feather)) | 1)
        cv2.GaussianBlur(small_fg, (k, k), 0, dst=small_fg)
        alpha = cv2.resize(small_fg, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        k = max(3, int(round(feather * 2)) | 1)
        alpha = cv2.GaussianBlur(fg, (k, k), 0)

    a3 = cv2.cvtColor(alpha, cv2.COLOR_GRAY2RGB)
    inv3 = cv2.bitwise_not(a3)
    fg_part = cv2.multiply(image, a3, scale=1.0 / 255.0)
    bg_part = cv2.multiply(bg, inv3, scale=1.0 / 255.0)
    cv2.add(fg_part, bg_part, dst=image)

    return image
