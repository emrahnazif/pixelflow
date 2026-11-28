# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/utils/predict_timing.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PredictTiming:
    """Step size in frame units (`frame_step`) and optional wall-clock gap (`elapsed_seconds`) for one predict step."""

    frame_step: float
    elapsed_seconds: float | None
    skip_update: bool = False
    frame_rate: float | None = None

    @property
    def skip_predict(self) -> bool:
        return self.frame_step <= 0.0

    @property
    def uses_elapsed_time(self) -> bool:
        return self.elapsed_seconds is not None


# One frame per step; elapsed time not tracked.
FIXED_RATE_TIMING = PredictTiming(frame_step=1.0, elapsed_seconds=None)
