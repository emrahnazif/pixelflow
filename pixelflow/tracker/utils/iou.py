# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/utils/iou.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: plain IoU comes from box_iou_batch below instead of supervision.
# ------------------------------------------------------------------------

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


def box_iou_batch(boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
    """IoU of every box in ``boxes_1`` (N, 4) with every box in ``boxes_2`` (M, 4), as float32 (N, M).

    Works in float64 and returns 0 where the union is empty.
    """
    boxes_1 = np.asarray(boxes_1, dtype=np.float64)
    boxes_2 = np.asarray(boxes_2, dtype=np.float64)
    top_left = np.maximum(boxes_1[:, None, :2], boxes_2[None, :, :2])
    bottom_right = np.minimum(boxes_1[:, None, 2:], boxes_2[None, :, 2:])
    size = np.clip(bottom_right - top_left, 0.0, None)
    inter = size[..., 0] * size[..., 1]
    area_1 = (boxes_1[:, 2] - boxes_1[:, 0]) * (boxes_1[:, 3] - boxes_1[:, 1])
    area_2 = (boxes_2[:, 2] - boxes_2[:, 0]) * (boxes_2[:, 3] - boxes_2[:, 1])
    union = area_1[:, None] + area_2[None, :] - inter
    out = np.zeros(inter.shape, dtype=np.float32)
    np.divide(inter, union, out=out, where=union > 0)
    return out


class BaseIoU(ABC):
    """Abstract pairwise box similarity metric; subclasses override `_compute`."""

    def compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        """Compute `(N, M)` pairwise similarity for finite XYXY boxes, returning zeros if either input is empty."""
        if not np.isfinite(boxes_1).all():
            raise ValueError("boxes_1 contains non-finite values (NaN or inf)")
        if not np.isfinite(boxes_2).all():
            raise ValueError("boxes_2 contains non-finite values (NaN or inf)")
        if len(boxes_1) == 0 or len(boxes_2) == 0:
            return np.zeros((len(boxes_1), len(boxes_2)), dtype=np.float64)
        return self._compute(boxes_1, boxes_2)

    @abstractmethod
    def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        pass

    def normalize_for_fusion(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """Map similarity values into `[0, 1]` for BoT-SORT score fusion (identity by default)."""
        return similarity_matrix


class IoU(BaseIoU):
    """Standard Intersection over Union in `[0, 1]`."""

    def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:

        return box_iou_batch(boxes_1, boxes_2)


class BIoU(BaseIoU):
    """Buffered IoU: expands each box by `buffer_ratio` of its width/height on each side before IoU."""

    def __init__(self, buffer_ratio: float = 0.1) -> None:
        if buffer_ratio < 0:
            raise ValueError(f"buffer_ratio must be non-negative, got {buffer_ratio}")
        self.buffer_ratio = buffer_ratio

    def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        if self.buffer_ratio == 0:
            return box_iou_batch(boxes_1, boxes_2)

        boxes_1_b = boxes_1.astype(np.float64, copy=True)
        boxes_2_b = boxes_2.astype(np.float64, copy=True)

        w1 = boxes_1_b[:, 2] - boxes_1_b[:, 0]
        h1 = boxes_1_b[:, 3] - boxes_1_b[:, 1]
        w2 = boxes_2_b[:, 2] - boxes_2_b[:, 0]
        h2 = boxes_2_b[:, 3] - boxes_2_b[:, 1]

        r = self.buffer_ratio
        boxes_1_b[:, 0] -= r * w1
        boxes_1_b[:, 1] -= r * h1
        boxes_1_b[:, 2] += r * w1
        boxes_1_b[:, 3] += r * h1

        boxes_2_b[:, 0] -= r * w2
        boxes_2_b[:, 1] -= r * h2
        boxes_2_b[:, 2] += r * w2
        boxes_2_b[:, 3] += r * h2

        return box_iou_batch(boxes_1_b, boxes_2_b)


def _compute_iou_and_enclosing(
    boxes_1: np.ndarray, boxes_2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Intersection
    inter_x1 = np.maximum(boxes_1[:, np.newaxis, 0], boxes_2[np.newaxis, :, 0])
    inter_y1 = np.maximum(boxes_1[:, np.newaxis, 1], boxes_2[np.newaxis, :, 1])
    inter_x2 = np.minimum(boxes_1[:, np.newaxis, 2], boxes_2[np.newaxis, :, 2])
    inter_y2 = np.minimum(boxes_1[:, np.newaxis, 3], boxes_2[np.newaxis, :, 3])
    intersection = np.maximum(inter_x2 - inter_x1, 0) * np.maximum(inter_y2 - inter_y1, 0)

    # Areas and union. Extents are clamped at zero exactly as the intersection is
    # above. A box inverted on BOTH axes (``x2 < x1`` and ``y2 < y1``) has a negative
    # width and a negative height whose product is a spuriously positive area; that
    # inflates ``union`` past ``enclosing_area`` and flips GIoU's
    # ``(enclosing - union) / enclosing`` penalty into a bonus. A box inverted on one
    # axis instead yields a negative area that deflates the union. Clamping removes
    # both, and is a no-op for well-formed boxes.
    width_1 = np.maximum(boxes_1[:, 2] - boxes_1[:, 0], 0)
    height_1 = np.maximum(boxes_1[:, 3] - boxes_1[:, 1], 0)
    width_2 = np.maximum(boxes_2[:, 2] - boxes_2[:, 0], 0)
    height_2 = np.maximum(boxes_2[:, 3] - boxes_2[:, 1], 0)
    area_1 = width_1 * height_1
    area_2 = width_2 * height_2
    union = area_1[:, np.newaxis] + area_2[np.newaxis, :] - intersection

    iou = np.divide(
        intersection,
        union,
        out=np.zeros(intersection.shape, dtype=np.float64),
        where=union > 0,
    )

    # Smallest enclosing box C
    enc_x1 = np.minimum(boxes_1[:, np.newaxis, 0], boxes_2[np.newaxis, :, 0])
    enc_y1 = np.minimum(boxes_1[:, np.newaxis, 1], boxes_2[np.newaxis, :, 1])
    enc_x2 = np.maximum(boxes_1[:, np.newaxis, 2], boxes_2[np.newaxis, :, 2])
    enc_y2 = np.maximum(boxes_1[:, np.newaxis, 3], boxes_2[np.newaxis, :, 3])

    enc_w = enc_x2 - enc_x1
    enc_h = enc_y2 - enc_y1
    enclosing_area = enc_w * enc_h
    enclosing_diagonal_sq = enc_w**2 + enc_h**2

    return iou, intersection, union, enclosing_area, enclosing_diagonal_sq


def _shift_signed_to_unit_range(similarity_matrix: np.ndarray) -> np.ndarray:
    return np.clip((similarity_matrix + 1.0) / 2.0, 0.0, 1.0)


class GIoU(BaseIoU):
    """Generalized IoU in `[-1, 1]`, penalizing uncovered area inside the enclosing box."""

    def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        iou, _, union, enclosing_area, _ = _compute_iou_and_enclosing(boxes_1, boxes_2)

        penalty = np.divide(
            enclosing_area - union,
            enclosing_area,
            out=np.zeros(enclosing_area.shape, dtype=np.float64),
            where=enclosing_area > 0,
        )

        return iou - penalty

    def normalize_for_fusion(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """Shift `[-1, 1]` GIoU scores into `[0, 1]` for BoT-SORT fusion."""
        return _shift_signed_to_unit_range(similarity_matrix)


class DIoU(BaseIoU):
    """Distance IoU in `[-1, 1]`, penalizing normalized center-to-center distance."""

    _EPS = 1e-7

    def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        iou, _, _, _, enclosing_diagonal_sq = _compute_iou_and_enclosing(boxes_1, boxes_2)

        cx1 = (boxes_1[:, 0] + boxes_1[:, 2]) / 2
        cy1 = (boxes_1[:, 1] + boxes_1[:, 3]) / 2
        cx2 = (boxes_2[:, 0] + boxes_2[:, 2]) / 2
        cy2 = (boxes_2[:, 1] + boxes_2[:, 3]) / 2

        dx = cx1[:, np.newaxis] - cx2[np.newaxis, :]
        dy = cy1[:, np.newaxis] - cy2[np.newaxis, :]
        center_dist_sq = dx * dx + dy * dy

        denom = enclosing_diagonal_sq + self._EPS
        return iou - center_dist_sq / denom

    def normalize_for_fusion(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """Shift `[-1, 1]` DIoU scores into `[0, 1]` for BoT-SORT fusion."""
        return _shift_signed_to_unit_range(similarity_matrix)


class CIoU(BaseIoU):
    """Complete IoU: DIoU minus an aspect-ratio penalty (can dip below `-1`; clamped in `normalize_for_fusion`)."""

    _EPS = 1e-7

    def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        iou, _, _, _, enclosing_diagonal_sq = _compute_iou_and_enclosing(boxes_1, boxes_2)

        cx1 = (boxes_1[:, 0] + boxes_1[:, 2]) / 2
        cy1 = (boxes_1[:, 1] + boxes_1[:, 3]) / 2
        cx2 = (boxes_2[:, 0] + boxes_2[:, 2]) / 2
        cy2 = (boxes_2[:, 1] + boxes_2[:, 3]) / 2

        dx = cx1[:, np.newaxis] - cx2[np.newaxis, :]
        dy = cy1[:, np.newaxis] - cy2[np.newaxis, :]
        center_dist_sq = dx * dx + dy * dy

        denom = enclosing_diagonal_sq + self._EPS
        diou = iou - center_dist_sq / denom

        w1 = boxes_1[:, 2] - boxes_1[:, 0]
        h1 = boxes_1[:, 3] - boxes_1[:, 1]
        w2 = boxes_2[:, 2] - boxes_2[:, 0]
        h2 = boxes_2[:, 3] - boxes_2[:, 1]

        w_pred = w1[:, np.newaxis]
        h_pred = h1[:, np.newaxis]
        w_gt = w2[np.newaxis, :]
        h_gt = h2[np.newaxis, :]

        safe_h_pred = np.maximum(h_pred, self._EPS)
        safe_h_gt = np.maximum(h_gt, self._EPS)

        v = (4.0 / (np.pi**2)) * (np.arctan(w_pred / safe_h_pred) - np.arctan(w_gt / safe_h_gt)) ** 2
        alpha = np.divide(v, 1.0 - iou + v, out=np.zeros_like(v), where=(1.0 - iou + v) > 0)
        return diou - alpha * v

    def normalize_for_fusion(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """Shift and clamp CIoU scores into `[0, 1]` for BoT-SORT fusion."""
        return _shift_signed_to_unit_range(similarity_matrix)


_VARIANTS: dict[str, type[BaseIoU]] = {
    "iou": IoU,
    "giou": GIoU,
    "diou": DIoU,
    "ciou": CIoU,
    "biou": BIoU,
}


def variant_from_name(name: str) -> BaseIoU:
    """Resolve a case-insensitive IoU variant name (`iou`, `giou`, `diou`, `ciou`, `biou`) to an instance."""
    try:
        return _VARIANTS[name.lower()]()
    except KeyError as exc:
        raise ValueError(f"Unknown IoU variant {name!r}. Valid: {sorted(_VARIANTS)}") from exc
