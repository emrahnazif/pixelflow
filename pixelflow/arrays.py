"""Array plumbing shared by every converter.

Frameworks hand their outputs over as torch tensors, numpy arrays or plain lists,
and every converter has to flatten that to one shape before it can index anything.
One definition, so the detection and classification converters cannot disagree
about what a None or a CUDA tensor means.
"""

import numpy as np

__all__ = ["to_numpy", "box_iou_batch", "box_ios_batch"]


def to_numpy(array):
    """Return `array` as numpy, detaching torch tensors and passing None through."""
    if array is None:
        return None
    if hasattr(array, "detach"):
        array = array.detach().cpu()
    return np.asarray(array)


def box_iou_batch(boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
    """Pairwise IoU between `(N, 4)` and `(M, 4)` XYXY boxes, returning float64 `(N, M)`."""
    boxes_1 = np.asarray(boxes_1, dtype=np.float64).reshape(-1, 4)
    boxes_2 = np.asarray(boxes_2, dtype=np.float64).reshape(-1, 4)
    if len(boxes_1) == 0 or len(boxes_2) == 0:
        return np.zeros((len(boxes_1), len(boxes_2)), dtype=np.float64)
    top_left = np.maximum(boxes_1[:, None, :2], boxes_2[None, :, :2])
    bottom_right = np.minimum(boxes_1[:, None, 2:], boxes_2[None, :, 2:])
    size = np.clip(bottom_right - top_left, 0.0, None)
    inter = size[..., 0] * size[..., 1]
    area_1 = np.clip(boxes_1[:, 2] - boxes_1[:, 0], 0.0, None) * np.clip(boxes_1[:, 3] - boxes_1[:, 1], 0.0, None)
    area_2 = np.clip(boxes_2[:, 2] - boxes_2[:, 0], 0.0, None) * np.clip(boxes_2[:, 3] - boxes_2[:, 1], 0.0, None)
    union = area_1[:, None] + area_2[None, :] - inter
    out = np.zeros(inter.shape, dtype=np.float64)
    np.divide(inter, union, out=out, where=union > 0)
    return out


def box_ios_batch(boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
    """Pairwise IoS (intersection / smaller area) between `(N, 4)` and `(M, 4)` XYXY boxes."""
    boxes_1 = np.asarray(boxes_1, dtype=np.float64).reshape(-1, 4)
    boxes_2 = np.asarray(boxes_2, dtype=np.float64).reshape(-1, 4)
    if len(boxes_1) == 0 or len(boxes_2) == 0:
        return np.zeros((len(boxes_1), len(boxes_2)), dtype=np.float64)
    top_left = np.maximum(boxes_1[:, None, :2], boxes_2[None, :, :2])
    bottom_right = np.minimum(boxes_1[:, None, 2:], boxes_2[None, :, 2:])
    size = np.clip(bottom_right - top_left, 0.0, None)
    inter = size[..., 0] * size[..., 1]
    area_1 = np.clip(boxes_1[:, 2] - boxes_1[:, 0], 0.0, None) * np.clip(boxes_1[:, 3] - boxes_1[:, 1], 0.0, None)
    area_2 = np.clip(boxes_2[:, 2] - boxes_2[:, 0], 0.0, None) * np.clip(boxes_2[:, 3] - boxes_2[:, 1], 0.0, None)
    smaller = np.minimum(area_1[:, None], area_2[None, :])
    out = np.zeros(inter.shape, dtype=np.float64)
    np.divide(inter, smaller, out=out, where=smaller > 0)
    return out
