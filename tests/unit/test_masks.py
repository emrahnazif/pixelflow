"""
Unit tests for raster-mask to polygon conversion.

Covers pf.mask_to_polygon, Detection.masks_to_segments and
Detections.masks_to_segments, plus the simplifier they share a module boundary with.
"""

import cv2
import numpy as np
import pytest

import pixelflow as pf
import pixelflow.masks
from pixelflow.masks import simplify_polygon
from pixelflow.validators import validate_polygon


def polygon_bbox(polygon):
    """Axis-aligned box around a polygon or a list of polygon parts, as [x1, y1, x2, y2]."""
    points = np.asarray([p for part in polygon for p in part] if np.ndim(polygon[0]) == 2 else polygon)
    return [points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()]


def mask_bbox(mask):
    """The box a mask occupies in pixel-corner coordinates: the far edge is exclusive."""
    rows, cols = np.nonzero(mask)
    return [cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]


def polygon_area(polygon):
    """Shoelace area of a polygon."""
    points = np.asarray(polygon)
    x, y = points[:, 0], points[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def distance_to_outline(points, polygon):
    """Distance from each point to the nearest edge of a closed polygon."""
    points = np.asarray(points, dtype=float)
    polygon = np.asarray(polygon, dtype=float)
    starts, ends = polygon, np.roll(polygon, -1, axis=0)
    edge = ends - starts                                    # (E, 2)
    offset = points[:, None, :] - starts[None, :, :]        # (P, E, 2)
    t = (offset * edge).sum(-1) / (edge * edge).sum(-1)
    nearest = starts[None] + np.clip(t, 0, 1)[..., None] * edge[None]
    return np.linalg.norm(points[:, None, :] - nearest, axis=-1).min(axis=1)


def smooth_blob(height=1281, width=1920):
    """A large three-lobed blob, the shape of a typical full-frame object mask."""
    rows, cols = np.mgrid[0:height, 0:width]
    dy, dx = rows - height / 2, cols - width / 2
    radius = 400 + 50 * np.sin(3 * np.arctan2(dy, dx))
    return np.hypot(dy, dx) < radius


# ============================================================================
# mask_to_polygon
# ============================================================================

class TestMaskToPolygon:
    """Test the single-mask conversion."""

    def test_rectangle_gives_its_four_pixel_corners(self):
        mask = np.zeros((40, 50), dtype=bool)
        mask[5:15, 10:20] = True  # columns 10..19, rows 5..14

        polygon = pf.mask_to_polygon(mask)

        assert len(polygon) == 4
        assert sorted(polygon) == [[10.0, 5.0], [10.0, 15.0], [20.0, 5.0], [20.0, 15.0]]

    @pytest.mark.parametrize("tolerance", [0, 0.5, 1.5, 5.0, 25.0])
    def test_bounding_box_equals_the_mask_box_at_any_tolerance(self, tolerance):
        mask = np.zeros((200, 300), dtype=np.uint8)
        cv2.ellipse(mask, (150, 100), (90, 60), 20, 0, 360, 1, -1)

        polygon = pf.mask_to_polygon(mask, tolerance=tolerance)

        assert polygon_bbox(polygon) == mask_bbox(mask)

    def test_concave_corner_is_exact(self):
        """An L-shape has one inner corner, which OpenCV's tracer cuts diagonally."""
        mask = np.zeros((10, 10), dtype=bool)
        mask[2:8, 2:4] = True
        mask[6:8, 2:8] = True

        polygon = pf.mask_to_polygon(mask, tolerance=0)

        assert sorted(polygon) == sorted(
            [[2.0, 2.0], [4.0, 2.0], [4.0, 6.0], [8.0, 6.0], [8.0, 8.0], [2.0, 8.0]]
        )

    def test_exact_outline_encloses_exactly_the_mask_area(self):
        mask = np.zeros((120, 120), dtype=np.uint8)
        cv2.circle(mask, (60, 60), 41, 1, -1)

        polygon = pf.mask_to_polygon(mask, tolerance=0)

        assert polygon_area(polygon) == mask.sum()

    def test_ring_keeps_only_the_outer_outline(self):
        disc = np.zeros((60, 60), dtype=np.uint8)
        cv2.circle(disc, (30, 30), 25, 1, -1)
        ring = disc.copy()
        cv2.circle(ring, (30, 30), 10, 0, -1)

        # The hole changes nothing: the ring and the solid disc trace identically.
        assert pf.mask_to_polygon(ring) == pf.mask_to_polygon(disc)
        assert polygon_area(pf.mask_to_polygon(ring, tolerance=0)) == disc.sum()

    def test_two_blobs_give_the_larger_one(self):
        mask = np.zeros((50, 80), dtype=bool)
        mask[5:10, 5:10] = True
        mask[20:40, 30:70] = True

        polygon = pf.mask_to_polygon(mask)

        assert polygon_bbox(polygon) == [30, 20, 70, 40]

    def test_pixels_touching_only_at_a_corner_are_separate_regions(self):
        mask = np.zeros((6, 6), dtype=bool)
        mask[1:3, 1:3] = True
        mask[3:5, 3:6] = True  # larger, meets the first only at corner (3, 3)

        polygon = pf.mask_to_polygon(mask, tolerance=0)

        assert polygon_bbox(polygon) == [3, 3, 6, 5]

    def test_empty_mask_gives_none(self):
        assert pf.mask_to_polygon(np.zeros((20, 20), dtype=bool)) is None
        assert pf.mask_to_polygon(np.zeros((0, 0), dtype=bool)) is None

    @pytest.mark.parametrize("tolerance", [0, 1.5, 10.0])
    def test_one_pixel_mask_gives_that_pixels_square(self, tolerance):
        """Documented choice: a valid polygon, never None, however large the tolerance."""
        mask = np.zeros((7, 7), dtype=bool)
        mask[3, 4] = True

        polygon = pf.mask_to_polygon(mask, tolerance=tolerance)

        assert sorted(polygon) == [[4.0, 3.0], [4.0, 4.0], [5.0, 3.0], [5.0, 4.0]]

    def test_one_pixel_wide_line_keeps_its_area(self):
        mask = np.zeros((20, 20), dtype=bool)
        mask[5, 2:18] = True

        polygon = pf.mask_to_polygon(mask)

        assert polygon_area(polygon) == 16
        assert polygon_bbox(polygon) == [2, 5, 18, 6]

    def test_mask_filling_the_whole_image(self):
        polygon = pf.mask_to_polygon(np.ones((30, 40), dtype=bool))

        assert sorted(polygon) == [[0.0, 0.0], [0.0, 30.0], [40.0, 0.0], [40.0, 30.0]]

    def test_uint8_255_mask_matches_boolean(self):
        mask = np.zeros((40, 50), dtype=bool)
        mask[5:25, 10:30] = True

        assert pf.mask_to_polygon(mask.astype(np.uint8) * 255) == pf.mask_to_polygon(mask)

    def test_output_is_already_in_segments_form(self):
        """Plain [[x, y], ...] floats that validate_polygon leaves untouched."""
        mask = np.zeros((200, 300), dtype=np.uint8)
        cv2.ellipse(mask, (150, 100), (90, 60), 20, 0, 360, 1, -1)

        polygon = pf.mask_to_polygon(mask, tolerance=0.5)

        assert validate_polygon(polygon) == polygon
        assert all(type(value) is float for point in polygon for value in point)
        assert pf.Detection(segments=polygon).segments == [polygon]

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError, match="2D"):
            pf.mask_to_polygon(np.zeros((3, 20, 20), dtype=bool))
        with pytest.raises(ValueError, match="tolerance"):
            pf.mask_to_polygon(np.ones((5, 5), dtype=bool), tolerance=-1)


class TestMaskToPolygonRealSize:
    """Test a full-frame mask of a large smooth object."""

    @pytest.fixture(scope="class")
    def blob(self):
        return smooth_blob()

    @pytest.fixture(scope="class")
    def exact(self, blob):
        return pf.mask_to_polygon(blob, tolerance=0)

    @pytest.mark.parametrize("tolerance", [0.5, 1.0, 1.5, 3.0])
    def test_simplified_polygon_stays_within_tolerance(self, blob, exact, tolerance):
        polygon = pf.mask_to_polygon(blob, tolerance=tolerance)

        assert distance_to_outline(exact, polygon).max() <= tolerance + 1e-6

    def test_default_tolerance_gives_tens_of_points(self, blob, exact):
        polygon = pf.mask_to_polygon(blob)

        assert len(exact) > 1000  # the staircase it started from
        assert len(polygon) < 200

    def test_area_is_preserved(self, blob):
        polygon = pf.mask_to_polygon(blob)

        assert polygon_area(polygon) == pytest.approx(blob.sum(), rel=1e-3)


# ============================================================================
# masks_to_segments
# ============================================================================

def segmentation_result():
    """Three detections with raster masks, as a SAM-style model hands them over."""
    masks = np.zeros((3, 100, 120), dtype=bool)
    masks[0, 10:30, 10:50] = True
    masks[1, 40:90, 60:110] = True
    cv2.circle(masks[2].view(np.uint8), (40, 60), 25, 1, -1)
    boxes = np.array([mask_bbox(m) for m in masks], dtype=float)
    return pf.from_arrays(
        boxes, scores=[0.9, 0.8, 0.7], class_ids=[2, 0, 1], masks=masks,
        labels=["cat", "dog", "bird"],
    ), masks, boxes


class TestMasksToSegments:
    """Test filling segments across a whole result."""

    def test_fills_every_row_and_keeps_fields_aligned(self):
        detections, masks, boxes = segmentation_result()
        assert all(d.segments is None for d in detections)

        returned = detections.masks_to_segments()

        assert returned is detections
        assert len(detections) == 3
        for i, detection in enumerate(detections):
            assert detection.segments == [pf.mask_to_polygon(masks[i])]
            assert polygon_bbox(detection.segments) == detection.bbox == boxes[i].tolist()
            assert np.array_equal(detection.masks[0], masks[i])
        assert [d.class_id for d in detections] == [2, 0, 1]
        assert [d.class_name for d in detections] == ["bird", "cat", "dog"]
        assert [d.confidence for d in detections] == [0.9, 0.8, 0.7]

    def test_keep_masks_false_drops_the_rasters(self):
        detections, _, _ = segmentation_result()

        detections.masks_to_segments(keep_masks=False)

        assert all(d.masks is None for d in detections)
        assert all(d.segments is not None for d in detections)

    def test_tolerance_is_passed_through(self):
        detections, masks, _ = segmentation_result()

        detections.masks_to_segments(tolerance=0)

        assert detections[2].segments == [pf.mask_to_polygon(masks[2], tolerance=0)]
        assert len(detections[2].segments[0]) > len(pf.mask_to_polygon(masks[2]))

    def test_empty_mask_leaves_the_detection_unchanged(self):
        empty = np.zeros((50, 50), dtype=bool)
        detection = pf.Detection(bbox=[0, 0, 10, 10], masks=[empty])

        assert detection.masks_to_segments(keep_masks=False) is False
        assert detection.segments is None
        assert detection.masks[0] is empty  # not dropped: nothing replaced it

    def test_polygon_mask_and_missing_mask_are_left_unchanged(self):
        quad = [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0]]
        with_polygon = pf.Detection(bbox=[1, 1, 9, 9], masks=[quad], segments=quad)
        without_mask = pf.Detection(bbox=[1, 1, 9, 9], segments=quad)

        assert with_polygon.masks_to_segments(keep_masks=False) is False
        assert without_mask.masks_to_segments() is False
        assert with_polygon.masks == [quad]
        assert with_polygon.segments == without_mask.segments == [quad]

    def test_raster_replaces_existing_segments(self):
        """A model's own approximate polygon gives way to the exact outline."""
        mask = np.zeros((50, 50), dtype=bool)
        mask[10:20, 10:30] = True
        approximate = [[10, 10], [29, 10], [29, 19], [10, 19]]  # pixel centres
        detection = pf.Detection(bbox=[10, 10, 30, 20], masks=[mask], segments=approximate)

        assert detection.masks_to_segments() is True
        assert polygon_bbox(detection.segments) == [10, 10, 30, 20]

    def test_several_rasters_are_merged_into_one_outline(self):
        left = np.zeros((40, 40), dtype=bool)
        right = np.zeros((40, 40), dtype=bool)
        left[10:20, 5:20] = True
        right[10:20, 20:35] = True
        detection = pf.Detection(bbox=[5, 10, 35, 20], masks=[left, right])

        detection.masks_to_segments()

        assert len(detection.segments) == 1  # touching rasters merge into one region
        assert polygon_bbox(detection.segments) == [5, 10, 35, 20]

    def test_separate_regions_become_parts_largest_first(self):
        """An object split by occlusion keeps every part, so no geometry is lost."""
        mask = np.zeros((60, 60), dtype=bool)
        mask[5:10, 5:10] = True      # small part, first in raster order
        mask[20:50, 20:50] = True    # large part
        detection = pf.Detection(bbox=[5, 5, 50, 50], masks=[mask])

        assert detection.masks_to_segments() is True

        assert len(detection.segments) == 2
        assert polygon_bbox(detection.segments[0]) == [20, 20, 50, 50]
        assert polygon_bbox(detection.segments[1]) == [5, 5, 10, 10]
        assert detection.segments[0] == pf.mask_to_polygon(mask)

    def test_result_survives_serialization(self):
        detections, _, _ = segmentation_result()

        payload = detections.masks_to_segments(keep_masks=False).to_dict()

        assert all(row["masks"] is None for row in payload)
        assert payload[0]["segments"] == detections[0].segments

    def test_polygon_annotator_draws_the_result(self):
        detections, _, _ = segmentation_result()
        image = np.zeros((100, 120, 3), dtype=np.uint8)

        annotated = pf.annotate.polygon(image.copy(), detections.masks_to_segments())

        assert annotated.any()


# ============================================================================
# Simplification
# ============================================================================

class TestSimplify:
    """Test polygon simplification after the move from Shapely to OpenCV."""

    def test_simplify_polygon_drops_points_on_straight_runs(self):
        polygon = [(0, 0), (10, 0), (11, 0), (20, 0), (20, 10), (20, 20), (10, 20), (0, 20)]

        simplified = simplify_polygon(polygon, tolerance=1.0)

        assert sorted(simplified) == [[0.0, 0.0], [0.0, 20.0], [20.0, 0.0], [20.0, 20.0]]

    def test_simplify_polygon_accepts_a_closed_ring(self):
        ring = [(0, 0), (10, 0), (20, 0), (20, 20), (0, 20), (0, 0)]

        assert len(simplify_polygon(ring, tolerance=1.0)) == 4

    def test_simplify_polygon_keeps_fractional_coordinates(self):
        polygon = [[10.7, 5.25], [100.33, 5.25], [100.33, 80.9], [55.0, 81.0], [10.7, 80.9]]

        simplified = simplify_polygon(polygon, tolerance=1.0)

        assert all(point in polygon for point in simplified)

    def test_simplify_polygon_keeps_a_triangle_and_normalizes_it(self):
        triangle = [(0, 0), (10, 0), (5, 8)]

        assert simplify_polygon(triangle, tolerance=5.0) == [[0.0, 0.0], [10.0, 0.0], [5.0, 8.0]]

    def test_simplify_masks_leaves_rasters_alone(self):
        raster = np.zeros((20, 20), dtype=bool)
        raster[5:15, 5:15] = True
        polygon = [[0, 0], [10, 0], [20, 0], [20, 20], [0, 20]]
        detection = pf.Detection(bbox=[0, 0, 20, 20], masks=[raster, polygon])

        detection.simplify_masks(tolerance=1.0)

        assert detection.masks[0] is raster
        assert len(detection.masks[1]) == 4


class TestDecodeRle:
    """COCO RLE, as COCO datasets and Falcon Perception store masks."""

    def test_list_and_compressed_counts_decode_to_the_same_mask(self):
        from pixelflow.masks import decode_rle
        from tests.helpers import rle_to_string

        mask = np.zeros((5, 7), dtype=bool)
        mask[0:3, 0:2] = True   # starts on the first pixel: counts open with 0
        mask[2:5, 4:7] = True
        counts = pixelflow.masks.encode_rle(mask)["counts"]

        assert np.array_equal(decode_rle({"size": [5, 7], "counts": counts}), mask)
        assert np.array_equal(decode_rle({"size": [5, 7], "counts": rle_to_string(counts)}), mask)
        assert np.array_equal(decode_rle({"size": [5, 7], "counts": rle_to_string(counts).encode()}), mask)

    @pytest.mark.parametrize("rle, message", [
        ({"counts": [1]}, "needs 'size'"),
        ({"size": [2, 2], "counts": [1, 2]}, "cover 3 pixels, but size 2x2 has 4"),
    ])
    def test_malformed_rle_says_what_is_wrong(self, rle, message):
        from pixelflow.masks import decode_rle

        with pytest.raises(ValueError, match=message):
            decode_rle(rle)
