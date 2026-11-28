# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/core/ocsort/utils.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------
# Modified and adapted from OC-SORT https://github.com/noahcao/OC_SORT/
# Licensed under the MIT License [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import numpy as np


def _speed_direction_batch(track_boxes: np.ndarray, detection_boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    track_boxes = track_boxes[..., np.newaxis]
    CX1 = (detection_boxes[:, 0] + detection_boxes[:, 2]) / 2.0
    CY1 = (detection_boxes[:, 1] + detection_boxes[:, 3]) / 2.0
    CX2 = (track_boxes[:, 0] + track_boxes[:, 2]) / 2.0
    CY2 = (track_boxes[:, 1] + track_boxes[:, 3]) / 2.0
    dx = CX1 - CX2
    dy = CY1 - CY2
    norm = np.sqrt(dx**2 + dy**2) + 1e-6
    dx = dx / norm
    dy = dy / norm
    return dy, dx


def _build_direction_consistency_matrix_batch(
    tracklet_velocities: np.ndarray,
    reference_boxes: np.ndarray,
    detection_boxes: np.ndarray,
    velocity_mask: np.ndarray,
) -> np.ndarray:
    n_tracklets = tracklet_velocities.shape[0]
    n_detections = detection_boxes.shape[0] if len(detection_boxes) > 0 else 0

    if n_tracklets == 0 or n_detections == 0:
        return np.zeros((n_tracklets, n_detections), dtype=np.float32)

    # Compute association directions (from reference_boxes -> detection) in batch
    Y, X = _speed_direction_batch(reference_boxes, detection_boxes)

    # Expand velocities for broadcasting
    inertia_Y = tracklet_velocities[:, 0:1]  # (n_tracklets, 1)
    inertia_X = tracklet_velocities[:, 1:2]  # (n_tracklets, 1)

    # Compute cosine similarity (dot product of normalized vectors)
    diff_angle_cos = inertia_X * X + inertia_Y * Y
    diff_angle_cos = np.clip(diff_angle_cos, -1.0, 1.0)

    diff_angle = np.arccos(diff_angle_cos)
    angle_diff_cost = (np.pi / 2.0 - np.abs(diff_angle)) / np.pi

    angle_diff_cost = velocity_mask * angle_diff_cost

    return angle_diff_cost.astype(np.float32)
