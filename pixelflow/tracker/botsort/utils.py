# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/core/botsort/utils.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------

from collections.abc import Sequence

import numpy as np

from pixelflow.tracker.botsort.tracklet import BoTSORTTracklet
from pixelflow.tracker.utils.base_tracklet import BaseTracklet


def get_alive_tracklets(
    tracklets: Sequence[BoTSORTTracklet],
    minimum_consecutive_frames: int,
    maximum_frames_without_update: int,
    maximum_time_without_update: float | None = None,
) -> list[BoTSORTTracklet]:
    """Filter to tracklets within the lost-track budget that are active or mature."""
    alive_tracklets = []
    for tracker in tracklets:
        # Maturity is sticky: number_of_successful_updates is cumulative and
        # never decremented, but instant first-frame activation assigns
        # tracker_id before nsu reaches minimum_consecutive_frames. The
        # tracker_id != -1 guard keeps those instant-activated tracks alive
        # on a miss without waiting for nsu to catch up.
        is_mature = tracker.tracker_id != -1 or tracker.number_of_successful_updates >= minimum_consecutive_frames
        is_active = tracker.time_since_update == 0
        within_budget = BaseTracklet.within_lost_track_budget(
            tracker,
            maximum_frames_without_update=maximum_frames_without_update,
            maximum_time_without_update=maximum_time_without_update,
        )
        if within_budget and (is_mature or is_active):
            alive_tracklets.append(tracker)
    return alive_tracklets


def _fuse_score(iou_similarity: np.ndarray, scores: np.ndarray) -> np.ndarray:
    if iou_similarity.size == 0:
        return iou_similarity
    return iou_similarity * scores[np.newaxis, :]
