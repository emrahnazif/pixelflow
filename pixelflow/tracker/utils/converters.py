# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/utils/converters.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------

import numpy as np


def xyxy_to_xywh(xyxy: np.ndarray) -> np.ndarray:
    """Convert `(4,)` or `(N, 4)` `[x1, y1, x2, y2]` boxes to `[xc, yc, w, h]`."""
    if xyxy.ndim == 1:
        x1, y1, x2, y2 = xyxy.astype(np.float64)
        w = x2 - x1
        h = y2 - y1
        return np.array([x1 + w * 0.5, y1 + h * 0.5, w, h], dtype=np.float64)

    w = xyxy[:, 2] - xyxy[:, 0]
    h = xyxy[:, 3] - xyxy[:, 1]
    result = np.empty((xyxy.shape[0], 4), dtype=np.float64)
    result[:, 0] = xyxy[:, 0] + w * 0.5
    result[:, 1] = xyxy[:, 1] + h * 0.5
    result[:, 2] = w
    result[:, 3] = h
    return result


def xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    """Convert `(4,)` or `(N, 4)` `[xc, yc, w, h]` boxes to `[x1, y1, x2, y2]`."""
    if xywh.ndim == 1:
        single_xc, single_yc, single_w, single_h = xywh.astype(np.float64)
        single_hw, single_hh = single_w * 0.5, single_h * 0.5
        return np.array(
            [
                single_xc - single_hw,
                single_yc - single_hh,
                single_xc + single_hw,
                single_yc + single_hh,
            ],
            dtype=np.float64,
        )

    xc = xywh[:, 0]
    yc = xywh[:, 1]
    w = xywh[:, 2]
    h = xywh[:, 3]
    result = np.empty((xywh.shape[0], 4), dtype=np.float64)
    hw = w * 0.5
    hh = h * 0.5
    result[:, 0] = xc - hw
    result[:, 1] = yc - hh
    result[:, 2] = xc + hw
    result[:, 3] = yc + hh
    return result


def xyxy_to_xcycsr(xyxy: np.ndarray) -> np.ndarray:
    """Convert `(4,)` or `(N, 4)` `[x1, y1, x2, y2]` boxes to `[xc, yc, area, width/height]`."""
    if xyxy.ndim == 1:
        w = xyxy[2] - xyxy[0]
        h = xyxy[3] - xyxy[1]
        return np.array(
            [
                xyxy[0] + w * 0.5,
                xyxy[1] + h * 0.5,
                w * h,
                w / (h + 1e-6),
            ]
        )

    # Batch path — pre-allocated array avoids np.stack overhead
    w = xyxy[:, 2] - xyxy[:, 0]
    h = xyxy[:, 3] - xyxy[:, 1]
    result = np.empty((xyxy.shape[0], 4), dtype=np.float64)
    result[:, 0] = xyxy[:, 0] + w * 0.5
    result[:, 1] = xyxy[:, 1] + h * 0.5
    result[:, 2] = w * h
    result[:, 3] = w / (h + 1e-6)
    return result


def xcycsr_to_xyxy(xcycsr: np.ndarray) -> np.ndarray:
    """Convert `(4,)` or `(N, 4)` `[xc, yc, area, aspect_ratio]` boxes to `[x1, y1, x2, y2]`.

    Zero scale or aspect ratio collapses to a point at `(xc, yc)`; integer inputs promote to `float64`.
    """
    # Promote before arithmetic so integer products cannot overflow or truncate.
    if np.issubdtype(xcycsr.dtype, np.integer):
        xcycsr = xcycsr.astype(np.float64)

    if xcycsr.ndim == 1:
        w = np.sqrt(xcycsr[2] * xcycsr[3])
        h = xcycsr[2] / w if w != 0 else np.float64(0.0)
        hw, hh = w * 0.5, h * 0.5
        return np.array(
            [
                xcycsr[0] - hw,
                xcycsr[1] - hh,
                xcycsr[0] + hw,
                xcycsr[1] + hh,
            ]
        )

    # Batch path — pre-allocated array avoids np.stack overhead
    w = np.sqrt(xcycsr[:, 2] * xcycsr[:, 3])
    # Inner np.where substitutes 1.0 for zero denominators to suppress the
    # eager-evaluation divide-by-zero warning; outer np.where replaces those results with 0.0.
    h = np.where(w != 0, xcycsr[:, 2] / np.where(w != 0, w, 1.0), 0.0)
    # Integer inputs were promoted above; preserve the working dtype.
    result = np.empty((xcycsr.shape[0], 4), dtype=xcycsr.dtype)
    result[:, 0] = xcycsr[:, 0] - w * 0.5
    result[:, 1] = xcycsr[:, 1] - h * 0.5
    result[:, 2] = xcycsr[:, 0] + w * 0.5
    result[:, 3] = xcycsr[:, 1] + h * 0.5
    return result
