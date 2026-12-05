"""
Unit tests for pixelflow.annotators.

Annotators draw, so an assertion that only checks the returned array's shape
passes whether or not anything was drawn -- and passes just as happily when a
parameter is ignored outright. These tests assert on pixels instead: that the
colour asked for is the colour that appears, that a thicker line marks more
pixels than a thin one, that drawing lands inside the box it belongs to.

The rule each parameter test follows: it must fail if the annotator quietly
dropped that parameter.
"""

import numpy as np
import pytest

import pixelflow as pf
from tests.helpers import black_canvas as canvas, make_detections as detections


# ============================================================================
# Helpers
# ============================================================================

def marked(before, after):
    """How many pixels the annotator changed."""
    return int(np.any(before != after, axis=2).sum())


def colors_drawn(before, after):
    """The distinct RGB values the annotator introduced."""
    changed = np.any(before != after, axis=2)
    return {tuple(int(c) for c in px) for px in after[changed]}


BOX = [80, 60, 200, 170]


# ============================================================================
# box
# ============================================================================

class TestBox:

    def test_draws_inside_the_box_and_nowhere_else(self):
        """Drawing lands on the detection, not somewhere arbitrary."""
        before = canvas()
        after = pf.annotate.box(before.copy(), detections([BOX]))
        changed = np.any(before != after, axis=2)
        ys, xs = np.nonzero(changed)
        assert changed.any()
        assert xs.min() >= BOX[0] - 4 and xs.max() <= BOX[2] + 4
        assert ys.min() >= BOX[1] - 4 and ys.max() <= BOX[3] + 4

    def test_honours_the_requested_colour(self):
        """Regression: this passed for years while `colors` was ignored."""
        before = canvas()
        after = pf.annotate.box(before.copy(), detections([BOX]), colors=[(255, 0, 0)])
        assert colors_drawn(before, after) == {(255, 0, 0)}

    def test_different_colours_produce_different_output(self):
        """Two colours must not render identically."""
        red = pf.annotate.box(canvas(), detections([BOX]), colors=[(255, 0, 0)])
        blue = pf.annotate.box(canvas(), detections([BOX]), colors=[(0, 0, 255)])
        assert not np.array_equal(red, blue)

    def test_thicker_lines_mark_more_pixels(self):
        """Regression: this passed while `thickness` was ignored."""
        before = canvas()
        thin = marked(before, pf.annotate.box(before.copy(), detections([BOX]), thickness=1))
        thick = marked(before, pf.annotate.box(before.copy(), detections([BOX]), thickness=6))
        assert thick > thin

    def test_two_detections_draw_two_boxes(self):
        """Every detection is drawn, not just the first."""
        before = canvas()
        one = marked(before, pf.annotate.box(before.copy(), detections([BOX])))
        two = marked(before, pf.annotate.box(before.copy(),
                                             detections([BOX, [10, 10, 60, 50]])))
        assert two > one

    def test_empty_detections_leave_the_image_untouched(self):
        before = canvas()
        assert np.array_equal(pf.annotate.box(before.copy(), pf.Detections()), before)

    def test_returns_the_same_array_it_was_given(self):
        """Annotators draw in place and hand the array back."""
        image = canvas()
        assert pf.annotate.box(image, detections([BOX])) is image


# ============================================================================
# label
# ============================================================================

class TestLabel:

    def test_draws_something_for_a_named_detection(self):
        before = canvas()
        after = pf.annotate.label(before.copy(), detections([BOX]), texts=["person"])
        assert marked(before, after) > 0

    def test_custom_text_changes_what_is_drawn(self):
        """A different string must not render identically."""
        short = pf.annotate.label(canvas(), detections([BOX]), texts=["a"])
        long = pf.annotate.label(canvas(), detections([BOX]), texts=["a much longer label"])
        assert marked(canvas(), long) > marked(canvas(), short)

    def test_position_moves_the_label(self):
        """`position` must actually place the label somewhere else."""
        top = pf.annotate.label(canvas(), detections([BOX]), texts=["x"], position="top_left")
        bottom = pf.annotate.label(canvas(), detections([BOX]), texts=["x"], position="bottom_left")
        assert not np.array_equal(top, bottom)

    def test_detection_without_class_name_still_labels_with_its_score(self):
        """A from_sam-style detection has no name but does have a confidence."""
        before = canvas()
        after = pf.annotate.label(before.copy(), detections([BOX]))
        assert marked(before, after) > 0

    def test_empty_detections_leave_the_image_untouched(self):
        before = canvas()
        assert np.array_equal(pf.annotate.label(before.copy(), pf.Detections()), before)

    def test_label_at_top_edge_stays_inside_image(self):
        """Regression: a top_left label on a box at y1=0 was drawn off-screen at y < 0."""
        before = canvas()
        after = pf.annotate.label(before.copy(), detections([[20, 0, 120, 80]]),
                                  texts=["person"], position="top_left")
        assert marked(before, after) > 0

    def test_default_palette_is_true_rgb(self):
        """Regression: DEFAULT_PALETTE held BGR tuples labeled as RGB (orange drew blue)."""
        orange = pf.colors.DEFAULT_PALETTE[0]
        blue = pf.colors.DEFAULT_PALETTE[1]
        red = pf.colors.DEFAULT_PALETTE[3]
        assert orange[0] > orange[2]   # R > B for Vivid Orange
        assert blue[2] > blue[0]       # B > R for Strong Blue
        assert red[0] > red[2]         # R > B for Vivid Red


# ============================================================================
# mask / filled_box -- opacity blending
# ============================================================================

class TestMaskAndFilledBox:

    def _masked_detections(self):
        mask = np.zeros((240, 320), dtype=bool)
        mask[BOX[1]:BOX[3], BOX[0]:BOX[2]] = True
        result = detections([BOX])
        result[0].masks = [mask]
        return result

    def test_mask_fills_the_masked_region(self):
        before = canvas()
        after = pf.annotate.mask(before.copy(), self._masked_detections())
        assert marked(before, after) > 1000

    def test_mask_opacity_changes_intensity(self):
        """Opacity must blend, not be ignored."""
        faint = pf.annotate.mask(canvas(), self._masked_detections(), opacity=0.2)
        solid = pf.annotate.mask(canvas(), self._masked_detections(), opacity=0.9)
        assert solid.sum() > faint.sum()

    def test_mask_honours_the_requested_colour(self):
        before = canvas()
        after = pf.annotate.mask(before.copy(), self._masked_detections(),
                                 opacity=1.0, colors=[(255, 0, 0)])
        drawn = colors_drawn(before, after)
        assert drawn and all(r > g and r > b for r, g, b in drawn)

    def test_overlapping_masks_blend_each_pixel_once_in_the_later_colour(self):
        """Masks are drawn per bounding rectangle; a pixel two rectangles share must
        be blended once, from the original frame, in the later detection's colour."""
        first = np.zeros((240, 320), dtype=bool)
        first[50:150, 50:150] = True
        second = np.zeros((240, 320), dtype=bool)
        second[100:200, 100:200] = True
        result = detections([[50, 50, 150, 150], [100, 100, 200, 200]], class_ids=[0, 1])
        result[0].masks = [first]
        result[1].masks = [second]
        before = np.full((240, 320, 3), 100, dtype=np.uint8)
        after = pf.annotate.mask(before.copy(), result, opacity=0.5,
                                 colors=[(200, 0, 0), (0, 0, 200)])
        assert tuple(after[120, 120]) == (50, 50, 150)   # shared: second colour, blended once
        assert tuple(after[60, 60]) == (150, 50, 50)     # first only
        assert tuple(after[190, 190]) == (50, 50, 150)   # second only
        assert tuple(after[10, 10]) == (100, 100, 100)   # no mask

    def test_mask_without_masks_draws_nothing(self):
        before = canvas()
        after = pf.annotate.mask(before.copy(), detections([BOX]))
        assert np.array_equal(before, after)

    def test_filled_box_covers_more_than_an_outline(self):
        """A filled box is not an outline, whatever the thickness."""
        outline = marked(canvas(), pf.annotate.box(canvas(), detections([BOX]), thickness=2))
        filled = marked(canvas(), pf.annotate.filled_box(canvas(), detections([BOX]), opacity=1.0))
        assert filled > outline * 5

    def test_filled_box_opacity_changes_intensity(self):
        faint = pf.annotate.filled_box(canvas(), detections([BOX]), opacity=0.2)
        solid = pf.annotate.filled_box(canvas(), detections([BOX]), opacity=0.9)
        assert solid.sum() > faint.sum()


# ============================================================================
# blur / pixelate -- privacy annotators must actually destroy detail
# ============================================================================

class TestPrivacyAnnotators:

    def _textured(self):
        """An image with fine detail, so destroying it is measurable."""
        rng = np.random.default_rng(0)
        return rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)

    def _detail(self, image, bbox):
        """Local variance inside `bbox` -- high for texture, low once smoothed."""
        x1, y1, x2, y2 = bbox
        region = image[y1:y2, x1:x2].astype(float)
        return float(np.abs(np.diff(region, axis=0)).mean())

    def test_blur_destroys_detail_inside_the_box(self):
        """The whole point: the region must be less distinct afterwards."""
        image = self._textured()
        before = self._detail(image, BOX)
        after = self._detail(pf.annotate.blur(image.copy(), detections([BOX])), BOX)
        assert after < before / 2

    def test_blur_leaves_the_rest_of_the_image_alone(self):
        image = self._textured()
        blurred = pf.annotate.blur(image.copy(), detections([BOX]))
        assert np.array_equal(image[:BOX[1] - 20], blurred[:BOX[1] - 20])

    def test_stronger_blur_destroys_more(self):
        """`kernel_size` must not be ignored."""
        image = self._textured()
        light = self._detail(pf.annotate.blur(image.copy(), detections([BOX]), kernel_size=5), BOX)
        heavy = self._detail(pf.annotate.blur(image.copy(), detections([BOX]), kernel_size=51), BOX)
        assert heavy < light

    def test_pixelate_destroys_detail_inside_the_box(self):
        image = self._textured()
        before = self._detail(image, BOX)
        after = self._detail(pf.annotate.pixelate(image.copy(), detections([BOX])), BOX)
        assert after < before / 2

    def test_larger_pixels_destroy_more(self):
        """`pixel_size` must not be ignored."""
        image = self._textured()
        fine = self._detail(pf.annotate.pixelate(image.copy(), detections([BOX]), pixel_size=4), BOX)
        coarse = self._detail(pf.annotate.pixelate(image.copy(), detections([BOX]), pixel_size=40), BOX)
        assert coarse < fine

    def test_empty_detections_leave_the_image_untouched(self):
        image = self._textured()
        assert np.array_equal(pf.annotate.blur(image.copy(), pf.Detections()), image)
        assert np.array_equal(pf.annotate.pixelate(image.copy(), pf.Detections()), image)


# ============================================================================
# polygon / oval / anchors
# ============================================================================

class TestShapeAnnotators:

    def _with_segments(self):
        result = detections([BOX])
        result[0].segments = [[90, 70], [190, 70], [190, 160], [90, 160]]
        return result

    def test_polygon_traces_the_segment(self):
        before = canvas()
        after = pf.annotate.polygon(before.copy(), self._with_segments())
        assert marked(before, after) > 0

    def test_polygon_honours_the_requested_colour(self):
        before = canvas()
        after = pf.annotate.polygon(before.copy(), self._with_segments(), colors=[(255, 0, 0)])
        assert colors_drawn(before, after) == {(255, 0, 0)}

    def test_polygon_thickness_marks_more_pixels(self):
        before = canvas()
        thin = marked(before, pf.annotate.polygon(before.copy(), self._with_segments(), thickness=1))
        thick = marked(before, pf.annotate.polygon(before.copy(), self._with_segments(), thickness=5))
        assert thick > thin

    def test_polygon_draws_every_part_of_a_split_object(self):
        before = canvas()
        result = detections([BOX])
        result[0].segments = [[[90, 70], [120, 70], [120, 100]], [[160, 130], [190, 130], [190, 160]]]
        after = pf.annotate.polygon(before.copy(), result)
        changed = np.any(before != after, axis=2)
        assert changed[70:101, 90:121].any() and changed[130:161, 160:191].any()

    def test_effect_shapes_include_every_segment_part(self):
        from pixelflow.annotators._effects import _extract_contours
        det = pf.Detection(bbox=[0, 0, 50, 50],
                           segments=[[[0, 0], [10, 0], [10, 10]], [[30, 30], [50, 30], [50, 50]]])
        kind, polys = _extract_contours(det, "auto", (100, 100))
        assert kind == "poly" and len(polys) == 2

    def test_polygon_without_segments_draws_nothing(self):
        before = canvas()
        assert np.array_equal(pf.annotate.polygon(before.copy(), detections([BOX])), before)

    def test_oval_draws_near_the_box_bottom(self):
        """The oval is a ground-plane footprint, so it sits low in the box."""
        before = canvas()
        after = pf.annotate.oval(before.copy(), detections([BOX]))
        ys = np.nonzero(np.any(before != after, axis=2))[0]
        assert ys.size and ys.mean() > (BOX[1] + BOX[3]) / 2

    def test_oval_thickness_marks_more_pixels(self):
        before = canvas()
        thin = marked(before, pf.annotate.oval(before.copy(), detections([BOX]), thickness=1))
        thick = marked(before, pf.annotate.oval(before.copy(), detections([BOX]), thickness=5))
        assert thick > thin

    def test_anchors_radius_marks_more_pixels(self):
        before = canvas()
        small = marked(before, pf.annotate.anchors(before.copy(), detections([BOX]), radius=2))
        large = marked(before, pf.annotate.anchors(before.copy(), detections([BOX]), radius=10))
        assert large > small

    def test_anchors_strategy_moves_the_point(self):
        """Different anchor strategies must resolve to different positions."""
        center = pf.annotate.anchors(canvas(), detections([BOX]), strategy="center")
        bottom = pf.annotate.anchors(canvas(), detections([BOX]), strategy="bottom_center")
        assert not np.array_equal(center, bottom)


# ============================================================================
# keypoint annotators
# ============================================================================

class TestKeypointAnnotators:

    def _posed(self):
        result = detections([BOX])
        result[0].keypoints = [
            pf.KeyPoint(x=120, y=90, id=0, name="nose", confidence=0.9),
            pf.KeyPoint(x=100, y=130, id=1, name="left_shoulder", confidence=0.9),
            pf.KeyPoint(x=160, y=130, id=2, name="right_shoulder", confidence=0.9),
            pf.KeyPoint(x=110, y=200, id=3, name="left_hip", confidence=0.1),
        ]
        return result

    def test_keypoints_are_drawn(self):
        before = canvas()
        after = pf.annotate.keypoint(before.copy(), self._posed())
        assert marked(before, after) > 0

    def test_keypoint_radius_marks_more_pixels(self):
        before = canvas()
        small = marked(before, pf.annotate.keypoint(before.copy(), self._posed(), radius=2))
        large = marked(before, pf.annotate.keypoint(before.copy(), self._posed(), radius=8))
        assert large > small

    def test_min_confidence_hides_weak_keypoints(self):
        """The low-confidence hip should drop out at a high threshold."""
        before = canvas()
        permissive = marked(before, pf.annotate.keypoint(before.copy(), self._posed(),
                                                         min_confidence=0.0))
        strict = marked(before, pf.annotate.keypoint(before.copy(), self._posed(),
                                                     min_confidence=0.5))
        assert strict < permissive

    def test_detection_without_keypoints_draws_nothing(self):
        before = canvas()
        assert np.array_equal(pf.annotate.keypoint(before.copy(), detections([BOX])), before)

    def test_skeleton_connects_keypoints(self):
        """A skeleton draws lines, so it marks more than the joints alone."""
        before = canvas()
        joints = marked(before, pf.annotate.keypoint(before.copy(), self._posed(), radius=2))
        skeleton = marked(before, pf.annotate.keypoint_skeleton(
            before.copy(), self._posed(),
            connections=[("nose", "left_shoulder"), ("left_shoulder", "right_shoulder")]))
        assert skeleton > 0 and skeleton > joints / 2

    def test_skeleton_without_keypoints_draws_nothing(self):
        before = canvas()
        assert np.array_equal(
            pf.annotate.keypoint_skeleton(before.copy(), detections([BOX])), before)

    def test_skeleton_warns_when_keypoints_have_no_names(self):
        before = canvas()
        unnamed = pf.Detections([pf.Detection(
            bbox=list(BOX),
            keypoints=[pf.KeyPoint(x=100, y=100, id=0), pf.KeyPoint(x=120, y=120, id=1)],
        )])
        with pytest.warns(UserWarning, match="no keypoints have names"):
            after = pf.annotate.keypoint_skeleton(before.copy(), unnamed)
        assert np.array_equal(after, before)


# ============================================================================
# crossings -- takes a Crossings manager, not Detections
# ============================================================================

class TestCrossings:

    def _lines(self, *segments):
        crossings = pf.Crossings()
        for i, (start, end) in enumerate(segments):
            crossings.add_crossing(start=start, end=end, line_id=f"line{i}")
        return crossings

    def test_draws_the_line_where_it_was_placed(self):
        """The line is drawn along its own coordinates, not somewhere else."""
        before = canvas()
        after = pf.annotate.crossings(before.copy(),
                                      self._lines(((40, 120), (280, 120))))
        ys, xs = np.nonzero(np.any(before != after, axis=2))
        assert xs.size
        assert 40 - 30 <= xs.mean() <= 280 + 30
        assert abs(ys.mean() - 120) < 40

    def test_two_lines_mark_more_than_one(self):
        before = canvas()
        one = marked(before, pf.annotate.crossings(
            before.copy(), self._lines(((40, 120), (280, 120)))))
        two = marked(before, pf.annotate.crossings(
            before.copy(), self._lines(((40, 120), (280, 120)),
                                       ((160, 30), (160, 210)))))
        assert two > one

    def test_no_crossings_leaves_the_image_untouched(self):
        before = canvas()
        assert np.array_equal(pf.annotate.crossings(before.copy(), pf.Crossings()), before)

    def test_single_crossing_exported_and_crossings_forwards_kwargs(self):
        mgr = self._lines(((40, 120), (280, 120)))
        line = mgr.crossings[0]

        single = pf.annotate.crossing(canvas(), line, color=(0, 255, 0), thickness=4, display_text_box=False)
        multi = pf.annotate.crossings(canvas(), mgr, color=(0, 255, 0), thickness=4, display_text_box=False)
        assert np.array_equal(single, multi)
        # Green pixels were drawn along the line
        assert np.any((multi[:, :, 0] == 0) & (multi[:, :, 1] == 255) & (multi[:, :, 2] == 0))


# ============================================================================
# color_by and label colors/positions
# ============================================================================

class TestColorByAndLabelPolish:

    def test_color_by_track_and_instance_distinguish_same_class_boxes(self):
        dets = pf.Detections([
            pf.Detection(bbox=[20, 20, 80, 80], class_id=0, tracker_id=1),
            pf.Detection(bbox=[140, 20, 200, 80], class_id=0, tracker_id=2),
        ])
        palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]

        by_class = pf.annotate.box(canvas(), dets, thickness=2, colors=palette, color_by="class")
        assert tuple(by_class[20, 50]) == tuple(by_class[20, 170]) == (255, 0, 0)

        by_track = pf.annotate.box(canvas(), dets, thickness=2, colors=palette, color_by="track")
        assert tuple(by_track[20, 50]) == (0, 255, 0)
        assert tuple(by_track[20, 170]) == (0, 0, 255)

        by_instance = pf.annotate.box(canvas(), dets, thickness=2, colors=palette, color_by="instance")
        assert tuple(by_instance[20, 50]) == (255, 0, 0)
        assert tuple(by_instance[20, 170]) == (0, 255, 0)

        with pytest.raises(ValueError, match="color_by"):
            pf.annotate.box(canvas(), dets, color_by="invalid")

    def test_label_colors_palette_color_by_and_canonical_side_positions(self):
        dets = pf.Detections([
            pf.Detection(bbox=[40, 80, 120, 160], class_id=0, tracker_id=1, class_name="a"),
            pf.Detection(bbox=[180, 80, 260, 160], class_id=0, tracker_id=2, class_name="b"),
        ])
        palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]

        img = pf.annotate.label(canvas(), dets, colors=palette, color_by="instance")
        # First label uses red background, second uses green background
        assert np.any((img[:, :150, 0] == 255) & (img[:, :150, 1] == 0) & (img[:, :150, 2] == 0))
        assert np.any((img[:, 150:, 0] == 0) & (img[:, 150:, 1] == 255) & (img[:, 150:, 2] == 0))

        # left_center / right_center match legacy center_left / center_right
        a_left = pf.annotate.label(canvas(), dets[:1], texts=["hi"], position="left_center")
        b_left = pf.annotate.label(canvas(), dets[:1], texts=["hi"], position="center_left")
        assert np.array_equal(a_left, b_left)

        a_right = pf.annotate.label(canvas(), dets[:1], texts=["hi"], position="right_center")
        b_right = pf.annotate.label(canvas(), dets[:1], texts=["hi"], position="center_right")
        assert np.array_equal(a_right, b_right)

    def test_color_by_accepted_by_all_detection_annotators(self):
        mask_arr = np.zeros((240, 320), dtype=bool)
        mask_arr[40:100, 40:100] = True
        dets = pf.Detections([
            pf.Detection(
                bbox=[40, 40, 100, 100],
                class_id=0,
                tracker_id=3,
                masks=[mask_arr],
                segments=[[40, 40], [100, 40], [100, 100], [40, 100]],
                keypoints=[pf.KeyPoint(50, 50, 0, "nose", 0.9), pf.KeyPoint(80, 80, 1, "left_shoulder", 0.9)],
            )
        ])
        for fn, extra in [
            (pf.annotate.box, {}),
            (pf.annotate.filled_box, {}),
            (pf.annotate.mask, {}),
            (pf.annotate.polygon, {}),
            (pf.annotate.oval, {}),
            (pf.annotate.anchors, {}),
            (pf.annotate.keypoint, {}),
            (pf.annotate.keypoint_skeleton, {"connections": [("nose", "left_shoulder")]}),
            (pf.annotate.label, {"texts": ["ok"]}),
        ]:
            out = fn(canvas(), dets, color_by="track", **extra)
            assert out.shape == (240, 320, 3)


# ============================================================================
# Composition and edges
# ============================================================================

class TestCompositionAndEdges:

    def test_layers_accumulate(self):
        """Each annotator adds to what the previous one drew."""
        before = canvas()
        boxed = pf.annotate.box(before.copy(), detections([BOX]))
        both = pf.annotate.label(boxed.copy(), detections([BOX]), texts=["person"])
        assert marked(before, both) > marked(before, boxed)

    def test_privacy_pipeline_hides_then_marks(self):
        """Blur destroys the region, the box then marks where it was."""
        rng = np.random.default_rng(1)
        image = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        result = pf.annotate.box(pf.annotate.blur(image.copy(), detections([BOX])),
                                 detections([BOX]))
        assert not np.array_equal(result, image)

    def test_box_larger_than_the_image_does_not_raise(self):
        """Detections can extend past the frame after a transform."""
        image = canvas(100, 100)
        pf.annotate.box(image, detections([[-50, -50, 500, 500]]))

    def test_tiny_image_does_not_raise(self):
        pf.annotate.box(canvas(10, 10), detections([[1, 1, 8, 8]]))


# ============================================================================
# Stage 1.5A: TrueType font engine, pills, frosted glass, and smart layout
# ============================================================================

class TestTypographyAndLabelStudio:

    def test_all_bundled_fonts_and_hershey_render(self):
        dets = detections([BOX], labels=["person"])
        assert set(pf.annotate.AVAILABLE_FONTS) == {
            "sans", "mono", "condensed", "cyber", "playful", "pixel", "comic",
        }
        for font_name in (*pf.annotate.AVAILABLE_FONTS, "hershey"):
            base = canvas()
            out = pf.annotate.label(base.copy(), dets, texts=["Person #1: 0.94"], font=font_name)
            assert marked(base, out) > 0

    def test_custom_ttf_path_and_missing_font_error(self):
        from pathlib import Path
        ttf = Path(pf.annotate.__file__).resolve().parent / "fonts" / "mono.ttf"
        dets = detections([BOX], labels=["car"])
        out_path = pf.annotate.label(canvas(), dets, texts=["car"], font=ttf, font_size=16)
        out_name = pf.annotate.label(canvas(), dets, texts=["car"], font="mono", font_size=16)
        assert marked(canvas(), out_path) > 0
        assert out_path.shape == out_name.shape

        with pytest.raises(FileNotFoundError):
            pf.annotate.label(canvas(), dets, texts=["car"], font="/nonexistent/font.ttf")

    def test_unicode_turkish_renders_distinct_glyphs(self):
        dets = detections([BOX])
        img_tr = pf.annotate.label(canvas(), dets, texts=["İstanbul ğüşöçıİ"], font="sans", font_size=18)
        img_q = pf.annotate.label(canvas(), dets, texts=["?stanbul ???????"], font="sans", font_size=18)
        assert not np.array_equal(img_tr, img_q)

    def test_auto_contrast_text_color(self):
        dets = detections([BOX])
        # Bright yellow background should pick dark text, not white
        bright = pf.annotate.label(canvas(), dets, texts=["HI"], bg_color=(255, 255, 100), border_radius=0)
        assert np.any((bright[:, :, 0] < 80) & (bright[:, :, 1] < 80) & (bright[:, :, 2] < 80))
        # Dark navy background should pick bright white text
        dark = pf.annotate.label(canvas(), dets, texts=["HI"], bg_color=(10, 15, 40), border_radius=0)
        assert np.any((dark[:, :, 0] > 200) & (dark[:, :, 1] > 200) & (dark[:, :, 2] > 200))

    def test_frosted_glass_and_bg_opacity(self):
        rng = np.random.default_rng(7)
        textured = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        dets = detections([BOX])
        frosted = pf.annotate.label(textured.copy(), dets, texts=["glass"], blur_bg=True, border_radius=8)
        solid = pf.annotate.label(textured.copy(), dets, texts=["glass"], bg_opacity=1.0, border_radius=8)
        assert not np.array_equal(frosted, textured)
        assert not np.array_equal(frosted, solid)

    def test_smart_position_separates_overlapping_labels(self):
        # Two identical boxes would stack labels identically when smart_position=False
        dets = detections([[100, 100, 180, 180], [100, 100, 180, 180]])
        stacked = pf.annotate.label(
            canvas(), dets, texts=["label A", "label B"],
            colors=[(255, 0, 0), (0, 255, 0)], color_by="instance",
            smart_position=False, border_radius=0,
        )
        smart = pf.annotate.label(
            canvas(), dets, texts=["label A", "label B"],
            colors=[(255, 0, 0), (0, 255, 0)], color_by="instance",
            smart_position=True, border_radius=0,
        )
        # With smart_position=True, both red and green pills remain visible instead of green overwriting red
        red_stacked = int(np.sum((stacked[:, :, 0] == 255) & (stacked[:, :, 1] == 0) & (stacked[:, :, 2] == 0)))
        red_smart = int(np.sum((smart[:, :, 0] == 255) & (smart[:, :, 1] == 0) & (smart[:, :, 2] == 0)))
        assert red_smart > red_stacked

    def test_sprite_cache_hits_on_repeated_text(self):
        from pixelflow.annotators._text import _render_line_sprite
        _render_line_sprite.cache_clear()
        dets = detections([BOX])
        pf.annotate.label(canvas(), dets, texts=["cached-label-42"], font="mono", font_size=16)
        hits_before = _render_line_sprite.cache_info().hits
        pf.annotate.label(canvas(), dets, texts=["cached-label-42"], font="mono", font_size=16)
        assert _render_line_sprite.cache_info().hits > hits_before


class TestGlowAnnotator:

    def test_glow_box_blooms_outside_box_border(self):
        dets = detections([[60, 60, 140, 140]])
        base = canvas(240, 320)
        out = pf.annotate.glow(base.copy(), dets, shape="box", radius=20, intensity=1.0, colors=[(0, 255, 200)])
        # Pixels outside the box border (e.g. 6 px away) should receive bloom energy
        assert out[54, 100, 1] > 0
        # Pixels far away stay untouched
        assert np.all(out[0:10, 0:10] == 0)

    def test_glow_auto_uses_segments_and_masks(self):
        poly = [[60, 60], [140, 60], [140, 140], [60, 140]]
        det_seg = pf.Detections([pf.Detection(bbox=[60, 60, 140, 140], segments=poly, class_id=0)])
        out_seg = pf.annotate.glow(canvas(240, 320), det_seg, shape="auto", radius=16)
        assert marked(canvas(240, 320), out_seg) > 0

        mask_arr = np.zeros((240, 320), dtype=bool)
        mask_arr[70:130, 70:130] = True
        det_mask = pf.Detections([pf.Detection(bbox=[70, 70, 130, 130], masks=[mask_arr], class_id=1)])
        out_mask = pf.annotate.glow(canvas(240, 320), det_mask, shape="mask", radius=16)
        assert marked(canvas(240, 320), out_mask) > 0

    def test_glow_core_false_and_invalid_shape(self):
        dets = detections([BOX])
        with_core = pf.annotate.glow(canvas(240, 320), dets, shape="box", radius=16, core=True)
        no_core = pf.annotate.glow(canvas(240, 320), dets, shape="box", radius=16, core=False)
        assert with_core.max() >= no_core.max()
        assert not np.array_equal(with_core, no_core)

        with pytest.raises(ValueError, match="shape"):
            pf.annotate.glow(canvas(), dets, shape="circle")

    def test_glow_merge_fuses_nearby_objects_without_interior_seam(self):
        # Two same-class boxes 8px apart (x=40..100 and x=108..168): separate glow draws
        # vertical borders inside the gap, whereas merge=24 fuses them into one outer hull.
        same_class = pf.Detections([
            pf.Detection(bbox=[40, 60, 100, 160], class_id=0, class_name="person"),
            pf.Detection(bbox=[108, 60, 168, 160], class_id=0, class_name="person"),
        ])
        separate = pf.annotate.glow(
            canvas(240, 240), same_class, shape="box", radius=16, thickness=3, merge=False,
            colors=[(0, 255, 200), (255, 0, 200)], color_by="instance",
        )
        merged = pf.annotate.glow(
            canvas(240, 240), same_class, shape="box", radius=16, thickness=3, merge=24,
            colors=[(0, 255, 200), (255, 0, 200)], color_by="instance",
        )
        # Interior vertical edge at x=100 disappears when fused; top bridge at x=104 is drawn
        assert int(merged[110, 100].max()) < int(separate[110, 100].max())
        assert int(merged[56:65, 104].max()) > 100

        # Different classes must NOT merge even when 8px apart (interior edges remain intact)
        diff_class = pf.Detections([
            pf.Detection(bbox=[40, 60, 100, 160], class_id=0, class_name="person"),
            pf.Detection(bbox=[108, 60, 168, 160], class_id=1, class_name="car"),
        ])
        unmerged_diff = pf.annotate.glow(
            canvas(240, 240), diff_class, shape="box", radius=16, thickness=3, merge=24,
            colors=[(0, 255, 200), (255, 0, 200)], color_by="class",
        )
        assert int(unmerged_diff[110, 100].max()) == int(separate[110, 100].max())



class TestTrailAnnotator:

    def _history(self):
        return [
            pf.Detections([pf.Detection(bbox=[20 + i * 20, 100, 60 + i * 20, 160], class_id=0, tracker_id=1)])
            for i in range(6)
        ]

    def test_trail_draws_fading_path_from_sequence(self):
        hist = self._history()
        base = canvas(240, 320)
        out = pf.annotate.trail(base.copy(), hist, colors=[(0, 255, 200)], fade=True, taper=True)
        assert marked(base, out) > 0
        # Head (near x=140, y=160) should be brighter than tail (near x=40, y=160)
        head_brightness = int(out[156:165, 130:145].max())
        tail_brightness = int(out[156:165, 38:52].max())
        assert head_brightness > tail_brightness > 0

    def test_trail_accepts_buffer_and_active_only(self):
        buf = pf.Buffer(frames=5)
        hist = self._history()
        last_frame = None
        for d in hist:
            _, f = buf.update(d, canvas(240, 320))
            if f is not None:
                last_frame = f
        assert last_frame is not None
        out = pf.annotate.trail(last_frame.copy(), buf, glow=12)
        assert marked(last_frame, out) > 0

        # When latest frame is empty, active_only=True draws nothing while active_only=False keeps trail
        hist_with_empty = hist + [pf.Detections()]
        assert marked(canvas(), pf.annotate.trail(canvas(), hist_with_empty, active_only=True)) == 0
        assert marked(canvas(), pf.annotate.trail(canvas(), hist_with_empty, active_only=False)) > 0

    def test_trail_skips_untracked_and_validates_position(self):
        untracked = [
            pf.Detections([pf.Detection(bbox=[20 + i * 10, 40, 60 + i * 10, 80], class_id=0)])
            for i in range(4)
        ]
        assert marked(canvas(), pf.annotate.trail(canvas(), untracked)) == 0
        with pytest.raises(ValueError, match="position"):
            pf.annotate.trail(canvas(), self._history(), position="bad_anchor")


class TestSpotlightAnnotator:

    def test_spotlight_dims_background_and_preserves_subject(self):
        base = np.full((240, 320, 3), 200, dtype=np.uint8)
        dets = detections([[80, 80, 160, 160]])
        out = pf.annotate.spotlight(base.copy(), dets, dim=0.5, shape="box")
        # Inside box preserved at 200, outside dimmed to ~100
        assert tuple(out[120, 120]) == (200, 200, 200)
        assert out[10, 10, 0] == 100

    def test_spotlight_desaturate_blur_feather_and_empty_detections(self):
        # Vivid red image so desaturation drops saturation clearly
        vivid = np.zeros((240, 320, 3), dtype=np.uint8)
        vivid[:, :] = (240, 20, 20)
        poly = [[80, 80], [160, 80], [160, 160], [80, 160]]
        dets = pf.Detections([pf.Detection(bbox=[80, 80, 160, 160], segments=poly, class_id=0)])

        out = pf.annotate.spotlight(
            vivid.copy(), dets, dim=0.2, desaturate=1.0, blur=12, padding=4, feather=10
        )
        # Subject stays vivid red (R >> G), background becomes neutral gray (R == G == B)
        assert int(out[120, 120, 0]) - int(out[120, 120, 1]) > 150
        assert abs(int(out[10, 10, 0]) - int(out[10, 10, 1])) <= 2

        # Empty detections dims entire frame cleanly (no bright flash)
        empty_out = pf.annotate.spotlight(vivid.copy(), pf.Detections(), dim=0.5)
        assert empty_out[120, 120, 0] < 130

        with pytest.raises(ValueError, match="shape"):
            pf.annotate.spotlight(vivid.copy(), dets, shape="triangle")


class TestContourRingsAnnotator:

    def test_contour_rings_draws_padded_rings_outside_polygon(self):
        poly = [[90, 90], [150, 90], [150, 150], [90, 150]]
        dets = pf.Detections([pf.Detection(bbox=[90, 90, 150, 150], segments=poly, class_id=0)])
        base = canvas(240, 240)
        out = pf.annotate.contour_rings(
            base.copy(), dets, rings=5, padding=8, spacing=6, dashes=5, duty=0.6,
            colors=[(0, 255, 200)],
        )
        # Rings sit outside the polygon (nothing drawn in the interior center)
        assert np.all(out[105:135, 105:135] == 0)
        assert marked(base, out) > 0

    def test_contour_rings_rotates_from_explicit_t_and_total_time(self):
        poly = [[80, 80], [160, 80], [160, 160], [80, 160]]
        d0 = pf.Detections([pf.Detection(bbox=[80, 80, 160, 160], segments=poly, class_id=0, total_time=0.0, first_seen_time=0.0)])
        d1 = pf.Detections([pf.Detection(bbox=[80, 80, 160, 160], segments=poly, class_id=0, total_time=0.5, first_seen_time=0.0)])

        # Automatic animation from det.total_time (no explicit t needed)
        f0 = pf.annotate.contour_rings(canvas(240, 240), d0, rings=3, speed=0.5)
        f1 = pf.annotate.contour_rings(canvas(240, 240), d1, rings=3, speed=0.5)
        assert not np.array_equal(f0, f1)

        # Explicit t overrides det.total_time cleanly
        ft = pf.annotate.contour_rings(canvas(240, 240), d0, rings=3, speed=0.5, t=0.5)
        assert np.array_equal(f1, ft)

    def test_contour_rings_custom_specs_glow_and_validation(self):
        dets = detections([[70, 70, 170, 170]])
        custom = [
            {"offset": 6, "dashes": 5, "duty": 0.6, "speed": 0.8, "thickness": 3, "color": (0, 255, 200)},
            {"offset": 14, "dashes": 5, "duty": 0.45, "speed": -0.3, "thickness": 2, "opacity": 0.6, "color": (255, 60, 160)},
        ]
        out = pf.annotate.contour_rings(canvas(240, 240), dets, rings=custom, t=0.25, glow=12, reveal=0.5)
        assert marked(canvas(240, 240), out) > 0

        with pytest.raises(ValueError, match="shape"):
            pf.annotate.contour_rings(canvas(), dets, shape="hex")

    def test_contour_rings_merge_same_class_only(self):
        # Two boxes 12px apart (x=40..100 and x=112..172) with offset=10 -> buffered rings
        # overlap in the middle gap (x=100..112). merge=True fuses same-class rings so
        # no ring lines cross the gap center, while different classes keep crossing rings.
        same = pf.Detections([
            pf.Detection(bbox=[40, 60, 100, 160], class_id=0, class_name="person"),
            pf.Detection(bbox=[112, 60, 172, 160], class_id=0, class_name="person"),
        ])
        diff = pf.Detections([
            pf.Detection(bbox=[40, 60, 100, 160], class_id=0, class_name="person"),
            pf.Detection(bbox=[112, 60, 172, 160], class_id=1, class_name="car"),
        ])
        spec = [{"offset": 10, "dashes": 0, "duty": 1.0, "speed": 0.0, "thickness": 2}]
        unmerged = pf.annotate.contour_rings(canvas(240, 240), same, rings=spec, merge=False)
        merged_same = pf.annotate.contour_rings(canvas(240, 240), same, rings=spec, merge=True)
        merged_diff = pf.annotate.contour_rings(canvas(240, 240), diff, rings=spec, merge=True)

        # Midpoint vertical gap (y=90..130, x=102..110) has lines when unmerged or different class,
        # but is completely clean when same-class rings fuse into one outer hull.
        assert int(unmerged[90:130, 101:111].max()) > 0
        assert int(merged_same[90:130, 101:111].max()) == 0
        assert int(merged_diff[90:130, 101:111].max()) > 0


class TestHeatmapAnnotator:

    def test_heatmap_single_image_leaves_cold_background_untinted(self):
        base = np.full((240, 320, 3), 100, dtype=np.uint8)
        dets = detections([[140, 100, 180, 140]])
        out = pf.annotate.heatmap(base.copy(), dets, position="center", radius=24, colormap="turbo")
        # Hotspot center (160, 120) is strongly colored
        assert not np.array_equal(out[120, 160], base[120, 160])
        # Far cold corner stays completely untouched (zero blue tint on empty background)
        assert tuple(out[5, 5]) == (100, 100, 100)

    def test_heatmap_history_sequence_buffer_and_custom_colormap(self):
        hist = [
            detections([[40 + i * 25, 100, 70 + i * 25, 140]])
            for i in range(6)
        ]
        out_seq = pf.annotate.heatmap(
            canvas(240, 320), hist, position="bottom_center", decay=0.9,
            colormap=[(0, 0, 40), (0, 245, 212), (255, 45, 149)],
        )
        assert marked(canvas(240, 320), out_seq) > 0

        buf = pf.Buffer(frames=5)
        last_frame = None
        for d in hist:
            _, f = buf.update(d, canvas(240, 320))
            if f is not None:
                last_frame = f
        assert last_frame is not None
        out_buf = pf.annotate.heatmap(last_frame.copy(), buf, colormap="inferno")
        assert marked(last_frame, out_buf) > 0

    def test_heatmap_validation_and_empty_inputs(self):
        base = canvas(240, 320)
        assert np.array_equal(pf.annotate.heatmap(base.copy(), pf.Detections()), base)
        assert np.array_equal(pf.annotate.heatmap(base.copy(), []), base)
        with pytest.raises(ValueError, match="colormap"):
            pf.annotate.heatmap(base.copy(), detections([BOX]), colormap="rainbow_unknown")
        with pytest.raises(ValueError, match="position"):
            pf.annotate.heatmap(base.copy(), detections([BOX]), position="bad_anchor")

    def test_heatmap_long_running_accumulator_half_life_and_headless(self):
        # 1. One-line live video via accumulator=pf.Heatmap(half_life=..., fps=...)
        heat = pf.Heatmap(half_life=60.0, fps=30.0, position="center")
        assert 0.99 < heat.decay < 1.0
        base = np.full((240, 320, 3), 80, dtype=np.uint8)
        d1 = detections([[60, 60, 100, 100]])
        d2 = detections([[180, 140, 220, 180]])

        out1 = pf.annotate.heatmap(base.copy(), d1, accumulator=heat)
        out2 = pf.annotate.heatmap(base.copy(), d2, accumulator=heat)
        assert heat.frames == 2
        assert heat.grid is not None
        assert heat.frame_size == (320, 240)
        # Both previous spot (80, 80) and new spot (200, 160) remain visible in out2
        assert not np.array_equal(out2[80, 80], base[80, 80])
        assert not np.array_equal(out2[160, 200], base[160, 200])

        # 2. Headless accumulation -> render directly from pf.Heatmap
        summary = pf.annotate.heatmap(base.copy(), heat, colormap="inferno")
        assert not np.array_equal(summary[80, 80], base[80, 80])
        assert heat.frames == 2  # rendering pf.Heatmap directly does not mutate it

        # 3. reset() clears accumulated heat cleanly
        heat.reset()
        assert heat.frames == 0
        assert np.array_equal(pf.annotate.heatmap(base.copy(), heat), base)

        # 4. Validation errors
        with pytest.raises(ValueError, match="either half_life or decay"):
            pf.Heatmap(decay=0.95, half_life=10.0)
        with pytest.raises(ValueError, match="not both"):
            pf.annotate.heatmap(base.copy(), heat, accumulator=heat)


class TestFastPaths:
    def test_dense_mask_extending_outside_bbox_falls_back_cleanly(self):
        base = np.full((160, 200, 3), 60, dtype=np.uint8)
        m = np.zeros((160, 200), dtype=bool)
        # Mask extends well outside bbox [20, 20, 50, 50]
        m[30:90, 30:110] = True
        dets = pf.Detections([pf.Detection(bbox=[20, 20, 50, 50], masks=[m], class_id=0)])

        out_mask = pf.annotate.mask(base.copy(), dets, opacity=0.5, colors=[(255, 0, 0)])
        assert not np.array_equal(out_mask[80, 100], base[80, 100])  # outside bbox, inside mask
        assert np.array_equal(out_mask[10, 10], base[10, 10])        # outside both

        out_spot = pf.annotate.spotlight(base.copy(), dets, dim=0.5)
        assert np.array_equal(out_spot[80, 100], base[80, 100])      # preserved outside bbox
        assert out_spot[10, 10, 0] < base[10, 10, 0]                 # dimmed outside mask

        out_glow = pf.annotate.glow(base.copy(), dets, radius=10, colors=[(0, 255, 0)])
        assert out_glow[89, 109, 1] > base[89, 109, 1]               # glow reaches outer mask edge

    def test_hershey_fast_path_and_rounded_pill_corners(self):
        base = np.full((160, 240, 3), 40, dtype=np.uint8)
        dets = pf.Detections([pf.Detection(bbox=[30, 50, 140, 120], class_name="car", confidence=0.9, class_id=0)])

        single = pf.annotate.label(
            base.copy(), dets, texts=["car 0.90"], font="hershey", border_radius=0, bg_opacity=1.0
        )
        multi = pf.annotate.label(
            base.copy(), dets, texts=["car 0.90\nline 2"], font="hershey", border_radius=0, bg_opacity=1.0
        )
        rounded = pf.annotate.label(
            base.copy(), dets, texts=["car 0.90"], font="hershey", border_radius=6, bg_opacity=1.0
        )
        assert marked(base, single) > 0
        assert marked(base, multi) > marked(base, single)
        # Rounded corners leave the 4 extreme corner pixels closer to background than sharp rect
        assert marked(base, rounded) < marked(base, single)
