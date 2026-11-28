# ------------------------------------------------------------------------
# Ported from roboflow/trackers, src/trackers/utils/matrix.py at commit 84569dc.
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
# Changes for PixelFlow: import paths only.
# ------------------------------------------------------------------------

from __future__ import annotations

import numpy as np


def _diagonal_matrix(values: list[float]) -> np.ndarray:
    size = len(values)
    matrix = np.zeros((size, size), dtype=np.float64)
    matrix.flat[:: size + 1] = values
    return matrix
