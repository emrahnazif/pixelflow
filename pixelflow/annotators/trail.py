from typing import TYPE_CHECKING, Dict, List, Literal, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from ..buffer import Buffer
    from ..detections import Detection, Detections

import cv2
import numpy as np

from ..colors import _get_color_for_prediction
from ..strategies import POINT_STRATEGIES, get_anchor_position
from ._effects import _composite_glow_canvas, _make_glow_canvas
from .utils import _get_adaptive_params

_FADE_BANDS = 8


def _extract_history(
    history: Union["Buffer", Sequence["Detections"]],
    max_length: Optional[int],
) -> List["Detections"]:
    # Support pf.Buffer directly: align trail head with Buffer's current delayed frame.
    if hasattr(history, "get_temporal_context") and hasattr(history, "results_buffer"):
        ctx = history.get_temporal_context()
        if ctx is not None:
            frames = list(ctx["past_results"]) + [ctx["current_results"]]
        else:
            frames = list(history.results_buffer)
    else:
        frames = list(history)

    frames = [f for f in frames if f is not None]
    if max_length is not None and max_length > 0:
        frames = frames[-max_length:]
    return frames


def _smooth_points(pts: np.ndarray) -> np.ndarray:
    if len(pts) < 3:
        return pts
    smoothed = pts.copy()
    smoothed[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
    return smoothed


def trail(
    image: np.ndarray,
    history: Union["Buffer", Sequence["Detections"]],
    position: Literal[
        "bottom_center",
        "center",
        "top_center",
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
        "left_center",
        "right_center",
    ] = "bottom_center",
    thickness: Optional[int] = None,
    taper: bool = True,
    fade: bool = True,
    opacity: float = 0.9,
    glow: int = 0,
    glow_intensity: float = 0.85,
    smooth: bool = True,
    active_only: bool = True,
    max_length: Optional[int] = None,
    colors: Optional[List[tuple]] = None,
    palette: str = "default",
    color_by: Literal["class", "track", "instance"] = "track",
) -> np.ndarray:
    """Draw fading, tapering motion trails per `tracker_id` from recent `Detections` in-place.

    `history` accepts a `pf.Buffer` or any oldest-to-newest sequence of `Detections`.
    Detections without `tracker_id` are skipped; `active_only=True` hides tracks absent
    from the latest frame.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."

    if position not in POINT_STRATEGIES:
        raise ValueError(
            f"Invalid position {position!r}. Expected one of {sorted(POINT_STRATEGIES)}"
        )

    frames = _extract_history(history, max_length)
    if len(frames) < 2:
        return image

    opacity = max(0.0, min(1.0, float(opacity)))
    if opacity <= 0.0 and glow <= 0:
        return image

    if thickness is None:
        thickness = max(2, int(round(_get_adaptive_params(image)["thickness"] * 1.4)))
    thickness = max(1, int(thickness))

    latest_ids = None
    if active_only:
        latest_ids = {
            det.tracker_id for det in frames[-1] if det.tracker_id is not None
        }
        if not latest_ids:
            return image

    # Collect per-track anchor histories oldest -> newest, keeping latest Detection for color lookup.
    tracks: Dict[int, List[Tuple[float, float]]] = {}
    latest_det: Dict[int, Tuple["Detection", int]] = {}
    for dets in frames:
        for idx, det in enumerate(dets):
            tid = det.tracker_id
            if tid is None or det.bbox is None:
                continue
            if latest_ids is not None and tid not in latest_ids:
                continue
            tracks.setdefault(tid, []).append(get_anchor_position(det.bbox, position))
            latest_det[tid] = (det, idx)

    valid_tracks: List[Tuple[np.ndarray, Tuple[int, int, int]]] = []
    for tid, raw_pts in tracks.items():
        if len(raw_pts) < 2:
            continue
        pts = np.asarray(raw_pts, dtype=np.float32)
        if smooth and len(pts) >= 3:
            pts = _smooth_points(pts)
        det, idx = latest_det[tid]
        color = _get_color_for_prediction(
            det, colors, palette=palette, color_by=color_by, index=idx
        )
        valid_tracks.append((pts, color))

    if not valid_tracks:
        return image

    img_h, img_w = image.shape[:2]

    # Optional quarter-res additive glow pass underneath the crisp trails.
    if glow > 0 and glow_intensity > 0.0:
        small, scale = _make_glow_canvas(image)
        for pts, color in valid_tracks:
            spts = np.round(pts / scale).astype(np.int32)
            n_seg = len(spts) - 1
            n_bands = min(_FADE_BANDS, n_seg) if (fade or taper) else 1
            for b in range(n_bands):
                i0 = (b * n_seg) // n_bands
                i1 = ((b + 1) * n_seg) // n_bands + 1
                u = (b + 1) / n_bands
                seg_color = tuple(int(c * (u ** 1.3)) for c in color[:3]) if fade else color[:3]
                seg_w = (
                    max(1, int(round(thickness * (0.3 + 0.7 * u) / scale)))
                    if taper
                    else max(1, thickness // scale)
                )
                cv2.polylines(small, [spts[i0:i1]], False, seg_color, seg_w, cv2.LINE_AA)
        _composite_glow_canvas(image, small, scale, radius=glow, intensity=glow_intensity)

    if opacity <= 0.0:
        return image

    # Composite each track strictly inside its own tight bounding ROI using a
    # single-channel alpha mask (no 3-channel overlay, no full-frame scan).
    pad = thickness + 2
    for pts, color in valid_tracks:
        rx1 = max(0, int(np.floor(pts[:, 0].min())) - pad)
        ry1 = max(0, int(np.floor(pts[:, 1].min())) - pad)
        rx2 = min(img_w, int(np.ceil(pts[:, 0].max())) + pad + 1)
        ry2 = min(img_h, int(np.ceil(pts[:, 1].max())) + pad + 1)
        if rx1 >= rx2 or ry1 >= ry2:
            continue

        alpha_buf = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
        local = np.round(pts - (rx1, ry1)).astype(np.int32)
        n_seg = len(local) - 1
        n_bands = min(_FADE_BANDS, n_seg) if (fade or taper) else 1

        for b in range(n_bands):
            i0 = (b * n_seg) // n_bands
            i1 = ((b + 1) * n_seg) // n_bands + 1
            u = (b + 1) / n_bands
            seg_w = max(1, int(round(thickness * (0.2 + 0.8 * u)))) if taper else thickness
            seg_a = int(round(255.0 * opacity * (u ** 1.4))) if fade else int(round(255.0 * opacity))
            if seg_a <= 0:
                continue
            cv2.polylines(alpha_buf, [local[i0:i1]], False, seg_a, seg_w, cv2.LINE_AA)

        hit = alpha_buf > 0
        if not hit.any():
            continue
        roi = image[ry1:ry2, rx1:rx2]
        a = alpha_buf[hit, None].astype(np.uint16)
        inv = 255 - a
        fg = np.array(color[:3], dtype=np.uint16)
        blended = fg * a + roi[hit].astype(np.uint16) * inv + 128
        roi[hit] = ((blended + (blended >> 8)) >> 8).astype(np.uint8)

    return image
