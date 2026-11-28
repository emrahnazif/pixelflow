# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/core/sort/utils.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------

from collections.abc import Sequence
from typing import TypeVar

from pixelflow.tracker.sort.tracklet import SORTTracklet
from pixelflow.tracker.utils.base_tracklet import BaseTracklet

T_SORTTracklet = TypeVar("T_SORTTracklet", bound="SORTTracklet")


def _get_alive_tracklets(
    tracklets: Sequence[T_SORTTracklet],
    minimum_consecutive_frames: int,
    maximum_frames_without_update: int,
    maximum_time_without_update: float | None = None,
) -> list[T_SORTTracklet]:
    alive_tracklets = []
    for tracklet in tracklets:
        is_mature = tracklet.number_of_successful_updates >= minimum_consecutive_frames
        is_active = tracklet.time_since_update == 0
        within_budget = BaseTracklet.within_lost_track_budget(
            tracklet,
            maximum_frames_without_update=maximum_frames_without_update,
            maximum_time_without_update=maximum_time_without_update,
        )
        if within_budget and (is_mature or is_active):
            alive_tracklets.append(tracklet)
    return alive_tracklets
