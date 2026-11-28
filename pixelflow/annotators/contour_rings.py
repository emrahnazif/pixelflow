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

    # Zero-allocation signed-area check for clockwise screen winding (+y down -> area2 > 0).
    x = pts[:, 0]
    y = pts[:, 1]
    area2 = float(
        np.dot(x[:-1], y[1:]) + x[-1] * y[0]
        - np.dot(y[:-1], x[1:]) - y[-1] * x[0]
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
    samples = max(5, min(20, int(round(dash_len / 7.5)) + 2))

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


def _geom_components(geom) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if geom.geom_type == "MultiPolygon":
        return [g for g in geom.geoms if not g.is_empty]
    return []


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

    flat_polys: List[Polygon] = []
    det_meta: List[Tuple[Any, int, int, Tuple[int, int, int], float, float, Tuple[float, float, float, float]]] = []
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
        det_meta.append((cls_key, start_i, len(flat_polys), det_color, det_t, reveal_scale, tuple(det.bbox)))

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

    # Queue translucent strokes so ALL translucent rings composite in ONE SIMD pass at the end.
    translucent_queue: List[Tuple[List[np.ndarray], Tuple[int, int, int], int, float, bool]] = []
    t_min_x = float("inf")
    t_min_y = float("inf")
    t_max_x = float("-inf")
    t_max_y = float("-inf")
    t_max_thick = 1

    def _emit_ring(
        polylines: List[np.ndarray],
        color: Tuple[int, int, int],
        rthick: int,
        ropacity: float,
        is_closed: bool,
        bounds: Tuple[float, float, float, float],
    ) -> None:
        nonlocal t_min_x, t_min_y, t_max_x, t_max_y, t_max_thick
        if not polylines:
            return
        if small is not None:
            s_polys = [p // scale for p in polylines]
            s_color = (int(color[0] * ropacity), int(color[1] * ropacity), int(color[2] * ropacity))
            s_thick = max(1, int(round((rthick + 1) / scale)))
            cv2.polylines(small, s_polys, isClosed=is_closed, color=s_color, thickness=s_thick, lineType=cv2.LINE_AA)
        if ropacity >= 0.99:
            cv2.polylines(image, polylines, isClosed=is_closed, color=color, thickness=rthick, lineType=cv2.LINE_AA)
        else:
            translucent_queue.append((polylines, color, rthick, ropacity, is_closed))
            bx0, by0, bx1, by1 = bounds
            if bx0 < t_min_x:
                t_min_x = bx0
            if by0 < t_min_y:
                t_min_y = by0
            if bx1 > t_max_x:
                t_max_x = bx1
            if by1 > t_max_y:
                t_max_y = by1
            if rthick > t_max_thick:
                t_max_thick = rthick

    if do_merge:
        class_groups: Dict[Any, List[int]] = defaultdict(list)
        for meta_idx, entry in enumerate(det_meta):
            class_groups[entry[0]].append(meta_idx)

        # Fast incremental Minkowski ring chain when all objects are past birth reveal and
        # no negative/non-monotonic offsets exist: U_{k+1} = buffer(U_k, delta) automatically
        # unions newly touching components in C without re-running unary_union per ring.
        sorted_specs = sorted(ring_specs, key=lambda s: s["offset"])
        use_incremental = (not has_reveal) and extra_bridge == 0.0 and sorted_specs[0]["offset"] >= 0.0

        if use_incremental:
            # Build one base union per class once; collect per-detection bounds for phase/color lookup.
            cls_keys = list(class_groups.keys())
            cls_geoms = []
            cls_det_info: List[List[Tuple[Tuple[float, float, float, float], Tuple[int, int, int], float]]] = []
            for ck in cls_keys:
                m_indices = class_groups[ck]
                geoms = []
                info = []
                for m_idx in m_indices:
                    _, start_i, end_i, det_color, det_t, _, bbox = det_meta[m_idx]
                    info.append((bbox, det_color, det_t))
                    geoms.extend(flat_polys[start_i:end_i])
                cls_geoms.append(geoms[0] if len(geoms) == 1 else shapely.unary_union(geoms))
                cls_det_info.append(info)

            geom_arr = np.array(cls_geoms, dtype=object)
            prev_offset = 0.0

            for spec in sorted_specs:
                delta = spec["offset"] - prev_offset
                prev_offset = spec["offset"]
                if delta > 0.0:
                    geom_arr = shapely.buffer(geom_arr, delta, quad_segs=3, join_style="round")
                    if simplify > 0.0:
                        geom_arr = shapely.simplify(geom_arr, min(1.5, simplify), preserve_topology=False)

                n_dashes = spec["dashes"]
                ring_duty = spec["duty"]
                is_closed = n_dashes <= 0 or ring_duty >= 0.999
                ring_thick = spec["thickness"]
                ring_opacity = spec["opacity"]
                if ring_opacity <= 0.01:
                    continue
                spec_color = spec["color"]
                off_pad = spec["offset"]

                for g, info in zip(geom_arr, cls_det_info):
                    for comp in _geom_components(g):
                        c_bounds = comp.bounds
                        c_minx, c_miny, c_maxx, c_maxy = c_bounds
                        if len(info) == 1:
                            _, best_color, best_t = info[0]
                        else:
                            best_t = -1.0
                            best_color = info[0][1]
                            for (gx0, gy0, gx1, gy1), dcol, dt_val in info:
                                if gx1 + off_pad < c_minx or gx0 - off_pad > c_maxx:
                                    continue
                                if gy1 + off_pad < c_miny or gy0 - off_pad > c_maxy:
                                    continue
                                if dt_val > best_t:
                                    best_t = dt_val
                                    best_color = dcol
                            if best_t < 0.0:
                                best_t = info[0][2]

                        ring_color = (spec_color or best_color)[:3]
                        ring_phase = (spec["phase"] + best_t * spec["speed"]) % 1.0
                        ext = shapely.get_coordinates(comp.exterior).astype(np.float32)
                        pts2, cum2, total_len = _canonicalize_ring(ext)
                        if total_len <= 1e-3:
                            continue
                        arcs = _sample_dashes(pts2, cum2, total_len, n_dashes, ring_duty, ring_phase)
                        _emit_ring(arcs, ring_color, ring_thick, ring_opacity, is_closed, c_bounds)
        else:
            # General merge path (supports per-object birth reveal and explicit pixel bridge distance).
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

                for meta_indices in class_groups.values():
                    group_geoms = []
                    group_entries = []
                    for m_idx in meta_indices:
                        _, start_i, end_i, det_color, det_t, reveal_scale, _ = det_meta[m_idx]
                        if spec_opacity * reveal_scale <= 0.01:
                            continue
                        for p_idx in range(start_i, end_i):
                            g = buffered[p_idx]
                            if g is not None and not g.is_empty:
                                group_geoms.append(g)
                                group_entries.append((g.bounds, det_color, det_t, reveal_scale))
                    if not group_geoms:
                        continue

                    if len(group_geoms) == 1:
                        unioned = group_geoms[0]
                    elif extra_bridge > 0.0:
                        half = extra_bridge * 0.5
                        unioned = shapely.buffer(
                            shapely.unary_union(shapely.buffer(np.array(group_geoms, dtype=object), half, quad_segs=3)),
                            -half,
                            quad_segs=3,
                        )
                    else:
                        unioned = shapely.unary_union(group_geoms)

                    for comp in _geom_components(unioned):
                        c_bounds = comp.bounds
                        c_minx, c_miny, c_maxx, c_maxy = c_bounds
                        best_t = -1.0
                        best_color = group_entries[0][1]
                        best_reveal = group_entries[0][3]
                        for (gx0, gy0, gx1, gy1), dcol, dt_val, rscale in group_entries:
                            if gx1 < c_minx or gx0 > c_maxx or gy1 < c_miny or gy0 > c_maxy:
                                continue
                            if dt_val > best_t:
                                best_t = dt_val
                                best_color = dcol
                                best_reveal = rscale
                        if best_t < 0.0:
                            best_t = group_entries[0][2]

                        ring_opacity = spec_opacity * best_reveal
                        if ring_opacity <= 0.01:
                            continue
                        ring_color = (spec_color or best_color)[:3]
                        ring_phase = (spec["phase"] + best_t * spec["speed"]) % 1.0
                        ext = shapely.get_coordinates(comp.exterior).astype(np.float32)
                        pts2, cum2, total_len = _canonicalize_ring(ext)
                        if total_len <= 1e-3:
                            continue
                        arcs = _sample_dashes(pts2, cum2, total_len, n_dashes, ring_duty, ring_phase)
                        _emit_ring(arcs, ring_color, ring_thick, ring_opacity, is_closed, c_bounds)
    else:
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

            for _, start_i, end_i, det_color, det_t, reveal_scale, _ in det_meta:
                ring_opacity = spec_opacity * reveal_scale
                if ring_opacity <= 0.01:
                    continue
                ring_color = (spec_color or det_color)[:3]
                ring_phase = (spec["phase"] + det_t * spec["speed"]) % 1.0
                for p_idx in range(start_i, end_i):
                    for comp in _geom_components(buffered[p_idx]):
                        ext = shapely.get_coordinates(comp.exterior).astype(np.float32)
                        pts2, cum2, total_len = _canonicalize_ring(ext)
                        if total_len <= 1e-3:
                            continue
                        arcs = _sample_dashes(pts2, cum2, total_len, n_dashes, ring_duty, ring_phase)
                        _emit_ring(arcs, ring_color, ring_thick, ring_opacity, is_closed, comp.bounds)

    # Composite ALL translucent rings in ONE single premultiplied SIMD ROI pass.
    if translucent_queue:
        pad = t_max_thick + 3
        rx1 = max(0, int(np.floor(t_min_x)) - pad)
        ry1 = max(0, int(np.floor(t_min_y)) - pad)
        rx2 = min(w, int(np.ceil(t_max_x)) + pad + 1)
        ry2 = min(h, int(np.ceil(t_max_y)) + pad + 1)
        if rx1 < rx2 and ry1 < ry2:
            rh, rw = ry2 - ry1, rx2 - rx1
            premul = np.zeros((rh, rw, 3), dtype=np.uint8)
            abuf = np.zeros((rh, rw), dtype=np.uint8)
            offset_xy = np.array([rx1, ry1], dtype=np.int32)
            # Draw faintest outer rings first so brighter inner rings win cleanly where they meet.
            for polys, rcol, rthick, rop, is_closed in reversed(translucent_queue):
                local = [p - offset_xy for p in polys]
                pcol = (int(rcol[0] * rop), int(rcol[1] * rop), int(rcol[2] * rop))
                cv2.polylines(premul, local, isClosed=is_closed, color=pcol, thickness=rthick, lineType=cv2.LINE_AA)
                cv2.polylines(abuf, local, isClosed=is_closed, color=int(round(rop * 255.0)), thickness=rthick, lineType=cv2.LINE_AA)
            inv3 = cv2.cvtColor(cv2.bitwise_not(abuf), cv2.COLOR_GRAY2RGB)
            roi = image[ry1:ry2, rx1:rx2]
            bg_part = cv2.multiply(roi, inv3, scale=1.0 / 255.0)
            cv2.add(premul, bg_part, dst=roi)

    if small is not None:
        _composite_glow_canvas(image, small, scale, radius=glow, intensity=glow_intensity)

    return image
