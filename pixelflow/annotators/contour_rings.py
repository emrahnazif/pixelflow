from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

if TYPE_CHECKING:
    from ..detections import Detections

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon

from ..colors import _get_color_for_prediction
from ._effects import _composite_glow_canvas, _extract_contours, _make_glow_canvas
from .utils import _get_adaptive_params


def _resolve_time(detection, t: Optional[float]) -> float:
    if t is not None:
        return float(t)
    total = getattr(detection, "total_time", None)
    if total is not None and (total > 0.0 or getattr(detection, "first_seen_time", None) is not None):
        return float(total)
    return 0.0


def _build_ring_specs(
    rings: Union[int, Sequence[Dict[str, Any]]],
    padding: int,
    spacing: int,
    dashes: int,
    duty: float,
    speed: float,
    base_thickness: int,
) -> List[Dict[str, Any]]:
    if isinstance(rings, int):
        count = max(0, rings)
        specs = []
        for i in range(count):
            # Inner rings spin faster & alternate direction; outer rings soften in opacity/width.
            direction = 1.0 if i % 2 == 0 else -1.0
            ring_speed = direction * speed * (1.35 / (1.0 + 0.55 * i))
            ring_opacity = max(0.35, 1.0 - 0.14 * i)
            ring_thick = max(1, base_thickness - (i // 2))
            specs.append({
                "offset": float(padding + i * spacing),
                "dashes": max(0, dashes + (i % 2) * 2 - (i // 2)),
                "duty": max(0.05, min(1.0, duty - 0.04 * i)),
                "speed": ring_speed,
                "phase": (i * 0.17) % 1.0,
                "thickness": ring_thick,
                "opacity": ring_opacity,
                "color": None,
            })
        return specs

    specs = []
    for i, cfg in enumerate(rings):
        direction = 1.0 if i % 2 == 0 else -1.0
        specs.append({
            "offset": float(cfg.get("offset", padding + i * spacing)),
            "dashes": int(cfg.get("dashes", dashes) or 0),
            "duty": max(0.05, min(1.0, float(cfg.get("duty", duty)))),
            "speed": float(cfg.get("speed", direction * speed)),
            "phase": float(cfg.get("phase", (i * 0.17) % 1.0)),
            "thickness": max(1, int(cfg.get("thickness", base_thickness))),
            "opacity": max(0.0, min(1.0, float(cfg.get("opacity", 1.0)))),
            "color": cfg.get("color", None),
        })
    return specs


def _canonicalize_ring(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Normalize closed ring to clockwise screen winding starting at topmost point (12 o'clock).

    Doubling the ring over `[0, 2L]` lets dashed arcs wrap smoothly across the 12-o'clock seam
    in a single vectorized `np.interp` call with zero seam chords.
    """
    if len(pts) > 1 and pts[0, 0] == pts[-1, 0] and pts[0, 1] == pts[-1, 1]:
        pts = pts[:-1]
    n = len(pts)
    if n < 3:
        return pts, np.zeros(0, dtype=np.float32), 0.0

    # Anchor vertex 0 at topmost point (min y) so contour start-index shifts never cause jitter.
    start = int(pts[:, 1].argmin())
    if start:
        pts = np.concatenate((pts[start:], pts[:start]), axis=0)

    # Consistent clockwise winding in screen coordinates (+y down): signed area > 0.
    area2 = float(
        np.dot(pts[:, 0], np.roll(pts[:, 1], -1))
        - np.dot(pts[:, 1], np.roll(pts[:, 0], -1))
    )
    if area2 < 0.0:
        pts = pts[::-1]

    pts2 = np.empty((2 * n + 1, 2), dtype=np.float32)
    pts2[:n] = pts
    pts2[n : 2 * n] = pts
    pts2[2 * n] = pts[0]

    dx = pts2[1 : n + 1, 0] - pts2[:n, 0]
    dy = pts2[1 : n + 1, 1] - pts2[:n, 1]
    seg_lens = np.hypot(dx, dy)
    total_len = float(seg_lens.sum())
    if total_len <= 1e-3:
        return pts, np.zeros(0, dtype=np.float32), 0.0

    cum2 = np.empty(2 * n + 1, dtype=np.float32)
    cum2[0] = 0.0
    np.cumsum(seg_lens, out=cum2[1 : n + 1])
    cum2[n + 1 :] = cum2[1 : n + 1] + total_len
    return pts2, cum2, total_len


def _sample_dashes(
    pts2: np.ndarray,
    cum2: np.ndarray,
    total_len: float,
    n_dashes: int,
    duty: float,
    phase: float,
) -> List[np.ndarray]:
    """Slice `n_dashes` evenly spaced arcs along the ring at normalized `phase` in `[0, 1)`."""
    if n_dashes <= 0 or duty >= 0.999:
        half = len(pts2) // 2 + 1
        return [np.round(pts2[:half]).astype(np.int32)]

    period = total_len / n_dashes
    dash_len = period * duty
    samples = max(6, min(24, int(round(dash_len / 6.0)) + 2))

    phase_s = (phase % 1.0) * total_len
    starts = (phase_s + np.arange(n_dashes, dtype=np.float32) * period) % total_len
    offsets = np.linspace(0.0, dash_len, samples, dtype=np.float32)
    s_grid = starts[:, None] + offsets[None, :]

    xs = np.interp(s_grid, cum2, pts2[:, 0])
    ys = np.interp(s_grid, cum2, pts2[:, 1])
    stacked = np.round(np.stack([xs, ys], axis=-1)).astype(np.int32)
    return [stacked[i] for i in range(n_dashes)]


def _base_polygons(
    detection,
    shape: str,
    frame_shape: Tuple[int, int],
    simplify: float,
) -> List[Polygon]:
    kind, geoms = _extract_contours(detection, shape, frame_shape)
    if not geoms:
        return []

    polys: List[Polygon] = []
    if kind == "box":
        (x1, y1), (x2, y2) = geoms[0]
        if x2 > x1 and y2 > y1:
            polys.append(Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)]))
        return polys

    for pts in geoms:
        if simplify > 0.0 and len(pts) > 12:
            approx = cv2.approxPolyDP(pts.reshape((-1, 1, 2)), simplify, True)[:, 0, :]
            if len(approx) >= 3:
                pts = approx
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty:
            polys.append(poly)
    return polys


def _exterior_arrays(geom) -> List[np.ndarray]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [shapely.get_coordinates(geom.exterior).astype(np.float32)]
    if geom.geom_type == "MultiPolygon":
        return [
            shapely.get_coordinates(g.exterior).astype(np.float32)
            for g in geom.geoms
            if not g.is_empty
        ]
    return []


def _draw_ring_polylines(
    image: np.ndarray,
    ring_polylines: List[np.ndarray],
    ring_color: Tuple[int, int, int],
    ring_thick: int,
    ring_opacity: float,
    is_closed: bool,
    bbox: Tuple[float, float, float, float],
    pad: int,
    small: Optional[np.ndarray],
    scale: int,
) -> None:
    if small is not None:
        s_polys = [p // scale for p in ring_polylines]
        s_color = tuple(int(c * ring_opacity) for c in ring_color)
        s_thick = max(1, int(round((ring_thick + 1) / scale)))
        cv2.polylines(small, s_polys, isClosed=is_closed, color=s_color, thickness=s_thick, lineType=cv2.LINE_AA)

    if ring_opacity >= 0.99:
        cv2.polylines(image, ring_polylines, isClosed=is_closed, color=ring_color, thickness=ring_thick, lineType=cv2.LINE_AA)
        return

    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    rx1 = max(0, int(np.floor(x1)) - pad)
    ry1 = max(0, int(np.floor(y1)) - pad)
    rx2 = min(w, int(np.ceil(x2)) + pad + 1)
    ry2 = min(h, int(np.ceil(y2)) + pad + 1)
    if rx1 < rx2 and ry1 < ry2:
        roi = image[ry1:ry2, rx1:rx2]
        overlay = roi.copy()
        offset_xy = np.array([rx1, ry1], dtype=np.int32)
        local = [p - offset_xy for p in ring_polylines]
        cv2.polylines(overlay, local, isClosed=is_closed, color=ring_color, thickness=ring_thick, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, ring_opacity, roi, 1.0 - ring_opacity, 0.0, dst=roi)


def contour_rings(
    image: np.ndarray,
    detections: "Detections",
    rings: Union[int, Sequence[Dict[str, Any]]] = 3,
    padding: int = 8,
    spacing: int = 6,
    dashes: int = 6,
    duty: float = 0.55,
    speed: float = 0.25,
    t: Optional[float] = None,
    thickness: Optional[int] = None,
    shape: Literal["auto", "box", "polygon", "mask"] = "auto",
    simplify: float = 2.0,
    reveal: float = 0.0,
    merge: Union[bool, int] = False,
    glow: int = 0,
    glow_intensity: float = 0.8,
    colors: Optional[List[tuple]] = None,
    palette: str = "default",
    color_by: Literal["class", "track", "instance"] = "class",
) -> np.ndarray:
    """Draw padded concentric rotating dashed contour rings around each detection in-place.

    Stateless on both images and video: phase advances from explicit `t` (seconds), else each
    detection's `total_time` (from `TimeTracker`), else `0.0`. Set `merge=True` (or a pixel
    bridge distance) to fuse overlapping/nearby same-class rings into shared outer contours.
    """
    assert isinstance(image, np.ndarray), "Input image must be a NumPy array."

    if len(detections) == 0:
        return image

    if shape not in ("auto", "box", "polygon", "mask"):
        raise ValueError(f"shape must be 'auto', 'box', 'polygon', or 'mask', got {shape!r}")

    if thickness is None:
        thickness = max(2, _get_adaptive_params(image)["thickness"])
    thickness = max(1, int(thickness))

    ring_specs = _build_ring_specs(rings, padding, spacing, dashes, duty, speed, thickness)
    if not ring_specs:
        return image

    h, w = image.shape[:2]

    # Gather all base polygons across the frame so Shapely can buffer them in C vector batches.
    flat_polys: List[Polygon] = []
    det_meta: List[Tuple[Any, int, int, Tuple[int, int, int], float, float, List[float]]] = []
    for idx, det in enumerate(detections):
        base_polys = _base_polygons(det, shape, (h, w), simplify)
        if not base_polys:
            continue
        start_i = len(flat_polys)
        flat_polys.extend(base_polys)
        det_color = _get_color_for_prediction(det, colors, palette=palette, color_by=color_by, index=idx)
        det_t = _resolve_time(det, t)
        reveal_scale = 1.0
        if reveal > 0.0 and det_t < reveal:
            u = max(0.0, min(1.0, det_t / reveal))
            reveal_scale = 1.0 - (1.0 - u) ** 3
        cls_key = det.class_id if det.class_id is not None else det.class_name
        det_meta.append((cls_key, start_i, len(flat_polys), det_color, det_t, reveal_scale, det.bbox))

    if not flat_polys:
        return image

    do_merge = bool(merge) and (merge is True or int(merge) > 0)
    extra_bridge = 0.0 if (merge is True or merge is False) else max(0.0, float(merge))

    poly_array = np.array(flat_polys, dtype=object)
    reveal_per_poly = np.ones(len(flat_polys), dtype=np.float64)
    has_reveal = False
    for _, start_i, end_i, _, _, rscale, _ in det_meta:
        if rscale < 0.999:
            reveal_per_poly[start_i:end_i] = rscale
            has_reveal = True

    small = None
    scale = 1
    if glow > 0 and glow_intensity > 0.0:
        small, scale = _make_glow_canvas(image)

    # Pre-group detection indices by class when merge is enabled.
    class_groups: Dict[Any, List[int]] = defaultdict(list)
    if do_merge:
        for meta_idx, entry in enumerate(det_meta):
            class_groups[entry[0]].append(meta_idx)

    # Batch-buffer all polygons per ring in C via shapely.buffer.
    for spec in ring_specs:
        base_offset = spec["offset"]
        if base_offset > 0.0:
            distances = base_offset * reveal_per_poly if has_reveal else base_offset
            buffered = shapely.buffer(poly_array, distances, quad_segs=3, join_style="round")
        else:
            buffered = poly_array

        n_dashes = spec["dashes"]
        ring_duty = spec["duty"]
        is_closed = n_dashes <= 0 or ring_duty >= 0.999
        ring_thick = spec["thickness"]
        spec_opacity = spec["opacity"]
        spec_color = spec["color"]

        if do_merge:
            for meta_indices in class_groups.values():
                if len(meta_indices) == 1:
                    _, start_i, end_i, det_color, det_t, reveal_scale, bbox = det_meta[meta_indices[0]]
                    ring_opacity = spec_opacity * reveal_scale
                    if ring_opacity <= 0.01:
                        continue
                    ring_color = (spec_color or det_color)[:3]
                    ring_phase = (spec["phase"] + det_t * spec["speed"]) % 1.0
                    ring_polylines: List[np.ndarray] = []
                    for p_idx in range(start_i, end_i):
                        for ext in _exterior_arrays(buffered[p_idx]):
                            pts2, cum2, total_len = _canonicalize_ring(ext)
                            if total_len > 1e-3:
                                ring_polylines.extend(
                                    _sample_dashes(pts2, cum2, total_len, n_dashes, ring_duty, ring_phase)
                                )
                    if ring_polylines:
                        pad = int(np.ceil(base_offset * reveal_scale)) + ring_thick + 4
                        _draw_ring_polylines(
                            image, ring_polylines, ring_color, ring_thick,
                            ring_opacity, is_closed, tuple(bbox), pad, small, scale,
                        )
                    continue

                # Same-class group with >= 2 detections: union touching buffered rings
                # (plus optional smooth morphological closing if an explicit pixel distance was given).
                group_geoms = []
                group_entries = []
                for m_idx in meta_indices:
                    entry = det_meta[m_idx]
                    _, start_i, end_i, det_color, det_t, reveal_scale, bbox = entry
                    if spec_opacity * reveal_scale <= 0.01:
                        continue
                    for p_idx in range(start_i, end_i):
                        g = buffered[p_idx]
                        if g is not None and not g.is_empty:
                            group_geoms.append(g)
                            group_entries.append((g, det_color, det_t, reveal_scale))

                if not group_geoms:
                    continue

                if extra_bridge > 0.0:
                    half = extra_bridge * 0.5
                    closed = shapely.buffer(
                        shapely.unary_union(shapely.buffer(np.array(group_geoms, dtype=object), half, quad_segs=3)),
                        -half,
                        quad_segs=3,
                    )
                    unioned = closed
                else:
                    unioned = shapely.unary_union(group_geoms)

                components = (
                    list(unioned.geoms)
                    if unioned.geom_type == "MultiPolygon"
                    else ([unioned] if unioned.geom_type == "Polygon" and not unioned.is_empty else [])
                )

                for comp in components:
                    if comp.is_empty:
                        continue
                    # Match contributing detections to pick stable longest-lived phase & color.
                    c_minx, c_miny, c_maxx, c_maxy = comp.bounds
                    best_t = -1.0
                    best_color = group_entries[0][1]
                    best_reveal = 1.0
                    for g, dcol, dt_val, rscale in group_entries:
                        gx0, gy0, gx1, gy1 = g.bounds
                        if gx1 < c_minx or gx0 > c_maxx or gy1 < c_miny or gy0 > c_maxy:
                            continue
                        if dt_val > best_t:
                            best_t = dt_val
                            best_color = dcol
                            best_reveal = rscale
                    if best_t < 0.0:
                        best_t = group_entries[0][2]
                        best_reveal = group_entries[0][3]

                    ring_opacity = spec_opacity * best_reveal
                    if ring_opacity <= 0.01:
                        continue
                    ring_color = (spec_color or best_color)[:3]
                    ring_phase = (spec["phase"] + best_t * spec["speed"]) % 1.0
                    ext = shapely.get_coordinates(comp.exterior).astype(np.float32)
                    pts2, cum2, total_len = _canonicalize_ring(ext)
                    if total_len <= 1e-3:
                        continue
                    ring_polylines = _sample_dashes(pts2, cum2, total_len, n_dashes, ring_duty, ring_phase)
                    if ring_polylines:
                        _draw_ring_polylines(
                            image, ring_polylines, ring_color, ring_thick,
                            ring_opacity, is_closed, (c_minx, c_miny, c_maxx, c_maxy),
                            ring_thick + 4, small, scale,
                        )
            continue

        for _, start_i, end_i, det_color, det_t, reveal_scale, bbox in det_meta:
            ring_opacity = spec_opacity * reveal_scale
            if ring_opacity <= 0.01:
                continue

            ring_color = (spec_color or det_color)[:3]
            ring_phase = (spec["phase"] + det_t * spec["speed"]) % 1.0

            ring_polylines = []
            for p_idx in range(start_i, end_i):
                for ext in _exterior_arrays(buffered[p_idx]):
                    pts2, cum2, total_len = _canonicalize_ring(ext)
                    if total_len <= 1e-3:
                        continue
                    ring_polylines.extend(
                        _sample_dashes(pts2, cum2, total_len, n_dashes, ring_duty, ring_phase)
                    )

            if not ring_polylines:
                continue

            pad = int(np.ceil(base_offset * reveal_scale)) + ring_thick + 4
            _draw_ring_polylines(
                image, ring_polylines, ring_color, ring_thick,
                ring_opacity, is_closed, tuple(bbox), pad, small, scale,
            )

    if small is not None:
        _composite_glow_canvas(image, small, scale, radius=glow, intensity=glow_intensity)

    return image
