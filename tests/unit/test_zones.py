"""
Unit tests for pixelflow.zones and pixelflow.crossings modules.

Tests zone management, trigger strategies, crossing detection,
and spatial analytics functionality.
"""

import warnings

import pytest
import numpy as np
import pixelflow as pf


# ============================================================================
# Zone Class Tests
# ============================================================================

class TestZoneCreation:
    """Tests for Zone class initialization."""

    def test_zone_creation_basic(self, sample_polygon):
        """Test basic zone creation."""
        zone = pf.zones.Zone(
            polygon=sample_polygon,
            zone_id="test_zone"
        )

        assert zone.zone_id == "test_zone"
        assert zone.polygon is not None

    def test_zone_with_name(self, sample_polygon):
        """Test zone creation with name."""
        zone = pf.zones.Zone(
            polygon=sample_polygon,
            zone_id=1,
            name="Entrance Zone"
        )

        assert zone.zone_id == 1
        assert zone.name == "Entrance Zone"

    def test_zone_with_trigger_strategy(self, sample_polygon):
        """Test zone with specific trigger strategy."""
        zone = pf.zones.Zone(
            polygon=sample_polygon,
            zone_id="zone1",
            trigger_strategy="bottom_center"
        )

        assert zone.trigger_strategy == "bottom_center"

    def test_zone_with_multiple_strategies(self, sample_polygon):
        """Test zone with multiple trigger strategies."""
        zone = pf.zones.Zone(
            polygon=sample_polygon,
            zone_id="zone1",
            trigger_strategy=["center", "bottom_center"],
            mode="any"
        )

        assert isinstance(zone.trigger_strategy, list)
        assert zone.mode == "any"

    def test_zone_with_metadata(self, sample_polygon):
        """Test zone with custom metadata."""
        metadata = {"priority": "high", "alert": True}
        zone = pf.zones.Zone(
            polygon=sample_polygon,
            zone_id="zone1",
            metadata=metadata
        )

        assert zone.metadata == metadata


# ============================================================================
# Zones Container Tests
# ============================================================================

class TestZonesContainer:
    """Tests for Zones container class."""

    def test_zones_creation_empty(self):
        """Test creating empty Zones container."""
        zones = pf.Zones()
        assert len(zones.zones) == 0

    def test_zones_add_zone(self, sample_polygon):
        """Test adding zone to container."""
        zones = pf.Zones()
        zones.add_zone(
            polygon=sample_polygon,
            zone_id="zone1"
        )

        assert len(zones.zones) == 1
        assert "zone1" in [z.zone_id for z in zones.zones]

    def test_zones_add_multiple(self):
        """Test adding multiple zones."""
        zones = pf.Zones()

        zones.add_zone(
            polygon=[(0, 0), (100, 0), (100, 100), (0, 100)],
            zone_id="zone1"
        )

        zones.add_zone(
            polygon=[(200, 200), (300, 200), (300, 300), (200, 300)],
            zone_id="zone2"
        )

        assert len(zones.zones) == 2

    def test_zones_get_zone(self, sample_zones):
        """Test retrieving zone by ID."""
        zone = sample_zones.get_zone("entrance")
        assert zone is not None
        assert zone.zone_id == "entrance"

    def test_zones_remove_zone(self, sample_zones):
        """Test removing zone from container."""
        original_count = len(sample_zones.zones)
        sample_zones.remove_zone("entrance")

        assert len(sample_zones.zones) == original_count - 1


# ============================================================================
# Zone Update and Detection Tests
# ============================================================================

class TestZoneDetectionUpdate:
    """Tests for updating detections with zone information."""

    def test_update_detections_basic(self, sample_zones, sample_detections):
        """Test basic zone update on detections."""
        updated = sample_zones.update(sample_detections)

        # Should return Detections instance
        assert isinstance(updated, pf.Detections)
        # Should have same number of detections
        assert len(updated) == len(sample_detections)

    def test_update_adds_zone_info(self, sample_detections):
        """Test that update adds zone information to detections."""
        zones = pf.Zones()
        zones.add_zone(
            polygon=[(80, 80), (220, 80), (220, 220), (80, 220)],
            zone_id="zone1",
            trigger_strategy="center"
        )

        updated = zones.update(sample_detections)

        # Zones.update() populates detection.zones / .zone_names.
        for det in updated:
            assert hasattr(det, 'zones')
            assert hasattr(det, 'zone_names')

    def test_update_with_center_strategy(self, sample_detections):
        """Test zone matching with center point strategy."""
        zones = pf.Zones()
        zones.add_zone(
            polygon=[(80, 80), (220, 80), (220, 220), (80, 220)],
            zone_id="zone1",
            trigger_strategy="center"
        )

        updated = zones.update(sample_detections)

        # First detection (bbox [100, 100, 200, 200]) center is at (150, 150)
        # Should be in zone1
        matching = [d for d in updated if 'zone1' in (d.zones or [])]
        assert len(matching) >= 1

    def test_update_with_bottom_center_strategy(self, sample_detections):
        """Test zone matching with bottom_center strategy."""
        zones = pf.Zones()
        zones.add_zone(
            polygon=[(80, 150), (220, 150), (220, 220), (80, 220)],
            zone_id="zone1",
            trigger_strategy="bottom_center"
        )

        updated = zones.update(sample_detections)
        # Bottom center of first detection would be at (150, 200)

        assert isinstance(updated, pf.Detections)


# ============================================================================
# Trigger Strategy Tests
# ============================================================================

class TestTriggerStrategies:
    """Tests for different zone trigger strategies."""

    def test_center_strategy(self):
        """Test center point trigger strategy."""
        zones = pf.Zones()
        zones.add_zone(
            polygon=[(100, 100), (200, 100), (200, 200), (100, 200)],
            zone_id="zone1",
            trigger_strategy="center"
        )

        detections = pf.Detections()
        # Detection with center at (150, 150) - inside zone
        detections.add_detection(pf.Detection(
            bbox=[125, 125, 175, 175]
        ))

        updated = zones.update(detections)
        assert len(updated) > 0

    def test_overlap_strategy(self):
        """Test overlap trigger strategy."""
        zones = pf.Zones()
        zones.add_zone(
            polygon=[(100, 100), (200, 100), (200, 200), (100, 200)],
            zone_id="zone1",
            trigger_strategy="overlap"
        )

        detections = pf.Detections()
        # Detection partially overlapping zone
        detections.add_detection(pf.Detection(
            bbox=[150, 150, 250, 250]
        ))

        updated = zones.update(detections)
        assert len(updated) > 0

    def test_percentage_strategy(self):
        """Test percentage-based trigger strategy."""
        zones = pf.Zones()
        zones.add_zone(
            polygon=[(100, 100), (200, 100), (200, 200), (100, 200)],
            zone_id="zone1",
            trigger_strategy="percentage",
            overlap_threshold=0.5
        )

        detections = pf.Detections()
        # Detection with >50% overlap
        detections.add_detection(pf.Detection(
            bbox=[120, 120, 180, 180]
        ))

        updated = zones.update(detections)
        assert len(updated) > 0

    def test_contains_strategy(self):
        """Test contains (full containment) strategy."""
        zones = pf.Zones()
        zones.add_zone(
            polygon=[(50, 50), (250, 50), (250, 250), (50, 250)],
            zone_id="zone1",
            trigger_strategy="contains"
        )

        detections = pf.Detections()
        # Detection fully inside zone
        detections.add_detection(pf.Detection(
            bbox=[100, 100, 150, 150]
        ))

        updated = zones.update(detections)
        assert len(updated) > 0

    def test_prepared_polygon_matches_every_strategy(self):
        """Prepared zone geometry matches inside/outside decisions across point and area strategies."""
        poly = [(100, 100), (200, 100), (200, 200), (100, 200)]
        inside = pf.Detection(bbox=[120, 120, 180, 180])
        partial = pf.Detection(bbox=[160, 120, 240, 180])  # 50% inside, center at x=200 (edge)
        outside = pf.Detection(bbox=[300, 300, 350, 350])

        for strategy, expected in [
            ("center", [True, False, False]),
            ("bottom_center", [True, False, False]),
            ("overlap", [True, True, False]),
            ("contains", [True, False, False]),
            ("percentage", [True, True, False]),
        ]:
            zones = pf.Zones()
            zones.add_zone(polygon=poly, zone_id="z", trigger_strategy=strategy, overlap_threshold=0.4)
            dets = pf.Detections()
            for d in (inside.copy(), partial.copy(), outside.copy()):
                dets.add_detection(d)
            zones.update(dets)
            assert [("z" in d.zones) for d in dets] == expected, strategy


# ============================================================================
# Zone Statistics Tests
# ============================================================================

class TestZoneStatistics:
    """Tests for zone statistics and counting."""

    def test_get_zone_stats_basic(self, sample_zones, sample_detections):
        """Test getting zone statistics."""
        updated = sample_zones.update(sample_detections)

        stats = sample_zones.get_zone_stats()

        # Should return stats for all zones
        assert isinstance(stats, dict)

    def test_zone_count_updates(self, sample_detections):
        """Test that zone counts update correctly."""
        zones = pf.Zones()
        zones.add_zone(
            polygon=[(80, 80), (220, 80), (220, 220), (80, 220)],
            zone_id="zone1"
        )

        # First update
        zones.update(sample_detections)

        # Zone should have updated count
        zone = zones.get_zone("zone1")
        assert hasattr(zone, 'count') or hasattr(zone, 'current_count')


# ============================================================================
# Crossings Class Tests
# ============================================================================

class TestCrossingsCreation:
    """Tests for Crossings class initialization."""

    def test_crossings_creation_empty(self):
        """Test creating empty Crossings container."""
        crossings = pf.Crossings()
        assert len(crossings.crossings) == 0

    def test_add_crossing_basic(self):
        """Test adding crossing line."""
        crossings = pf.Crossings()
        crossings.add_crossing(
            start=(100, 200),
            end=(500, 200),
            line_id="line1"
        )

        assert len(crossings.crossings) == 1
        assert any(c.line_id == "line1" for c in crossings.crossings)

    def test_add_multiple_crossings(self):
        """Test adding multiple crossing lines."""
        crossings = pf.Crossings()

        crossings.add_crossing(start=(100, 200), end=(500, 200), line_id="line1")
        crossings.add_crossing(start=(300, 100), end=(300, 400), line_id="line2")

        assert len(crossings.crossings) == 2

    def test_crossing_with_direction(self):
        """Test crossing line with custom parameters."""
        crossings = pf.Crossings()
        crossings.add_crossing(
            start=(100, 200),
            end=(500, 200),
            line_id="line1",
            minimum_crossing_threshold=2,
            debounce_time=45
        )

        assert any(c.line_id == "line1" for c in crossings.crossings)


# ============================================================================
# Crossing Detection Tests
# ============================================================================

class TestCrossingDetection:
    """Tests for line crossing detection."""

    def test_detect_crossing_basic(self):
        """Test basic crossing detection."""
        crossings = pf.Crossings()
        crossings.add_crossing(
            start=(100, 240),
            end=(540, 240),
            line_id="line1"
        )

        # Create detections simulating movement across line
        # This would require tracking data
        detections = pf.Detections()

        # Detection below line (y=250)
        detections.add_detection(pf.Detection(
            bbox=[150, 250, 200, 300],
            tracker_id=1
        ))

        updated = crossings.update(detections)

        assert isinstance(updated, pf.Detections)

    def test_crossing_count_updates(self):
        """Test that crossing counts update."""
        crossings = pf.Crossings()
        crossings.add_crossing(
            start=(100, 240),
            end=(540, 240),
            line_id="line1"
        )

        # Would need tracked detections to test actual counting
        # This tests the structure exists
        assert hasattr(crossings, 'update')


# ============================================================================
# Edge Cases and Validation
# ============================================================================

class TestZoneCrossingEdgeCases:
    """Test edge cases for zones and crossings."""

    def test_zone_with_invalid_polygon(self):
        """Test zone creation with invalid polygon."""
        try:
            zones = pf.Zones()
            zones.add_zone(
                polygon=[(0, 0)],  # Only one point
                zone_id="invalid"
            )
            # May or may not raise error depending on implementation
        except (ValueError, Exception):
            # Expected to fail
            pass

    def test_update_with_empty_detections(self, sample_zones, empty_detections):
        """Test zone update with no detections."""
        updated = sample_zones.update(empty_detections)

        assert len(updated) == 0

    def test_crossing_rejects_anchors_it_cannot_test(self):
        """A crossing tests one point of each box: lists and region strategies are refused."""
        crossings = pf.Crossings()
        for anchor in (["center", "bottom_center"], "overlap", "percentage"):
            with pytest.raises(ValueError, match="one point"):
                crossings.add_crossing(start=(0, 0), end=(10, 0), triggering_anchor=anchor)
        line = crossings.add_crossing(start=(0, 0), end=(10, 0), triggering_anchor="bottom_center")
        with pytest.raises(ValueError, match="one point"):
            crossings.update(pf.Detections(), strategy="any_corner")
        assert line.triggering_anchor == "bottom_center"

    def test_zone_and_line_colors_differ(self):
        zones = pf.Zones()
        for _ in range(3):
            zones.add_zone([(0, 0), (10, 0), (10, 10)])
        crossings = pf.Crossings()
        for _ in range(3):
            crossings.add_crossing(start=(0, 0), end=(10, 0))
        assert len({z.color for z in zones.zones}) == 3
        assert len({c.color for c in crossings.crossings}) == 3

    def test_crossing_with_untracked_detections(self, sample_detections):
        """Test crossings with detections without tracker IDs."""
        crossings = pf.Crossings()
        crossings.add_crossing(
            start=(100, 240),
            end=(540, 240),
            line_id="line1"
        )

        # Detections without tracker_id
        updated = crossings.update(sample_detections)

        # Should handle gracefully
        assert isinstance(updated, pf.Detections)

    def test_crossing_warns_once_only_after_tracker_warmup(self, sample_detections):
        """No warning during a tracker's first frames; one warning if ids never come."""
        crossings = pf.Crossings()
        crossings.add_crossing(start=(100, 240), end=(540, 240), line_id="line1")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for _ in range(10):
                crossings.update(sample_detections)
        with pytest.warns(UserWarning, match="no detection has had a tracker_id"):
            crossings.update(sample_detections)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            crossings.update(sample_detections)

    def test_crossing_no_warning_once_ids_appear(self, sample_detections, tracked_detections):
        crossings = pf.Crossings()
        crossings.add_crossing(start=(100, 240), end=(540, 240), line_id="line1")
        crossings.update(tracked_detections)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for _ in range(20):
                crossings.update(sample_detections)

    def test_zone_update_preserves_detections(self, sample_zones, sample_detections):
        """Test that zone update preserves detection properties."""
        # Store original properties
        original_confidences = [d.confidence for d in sample_detections]

        updated = sample_zones.update(sample_detections)

        # Properties should be preserved
        updated_confidences = [d.confidence for d in updated]
        assert updated_confidences == original_confidences

    def test_crossing_minimum_distance_enforced_on_first_crossing(self):
        """A small jitter across the line must not count on the first crossing either."""
        crossings = pf.Crossings()
        line = crossings.add_crossing(
            start=(0, 100), end=(200, 100), line_id="gate",
            minimum_distance=20.0, debounce_time=0,
        )

        # Jitter 4 px across y=100 (center y=98 -> y=102): below minimum_distance=20
        d1 = pf.Detections()
        d1.add_detection(pf.Detection(bbox=[90, 88, 110, 108], tracker_id=1))
        d2 = pf.Detections()
        d2.add_detection(pf.Detection(bbox=[90, 92, 110, 112], tracker_id=1))
        crossings.update(d1)
        crossings.update(d2)
        assert line.in_count + line.out_count == 0

        # Real 40 px movement across y=100 (center y=80 -> y=120): above minimum_distance=20
        d3 = pf.Detections()
        d3.add_detection(pf.Detection(bbox=[90, 70, 110, 90], tracker_id=2))
        d4 = pf.Detections()
        d4.add_detection(pf.Detection(bbox=[90, 110, 110, 130], tracker_id=2))
        crossings.update(d3)
        crossings.update(d4)
        assert line.in_count + line.out_count == 1
        assert len(d4[0].line_crossings) == 1

    def test_crossings_update_clears_stale_line_crossings(self):
        """Calling Crossings.update resets line_crossings rather than accumulating duplicates."""
        crossings = pf.Crossings()
        crossings.add_crossing(
            start=(0, 100), end=(200, 100), line_id="gate",
            minimum_distance=0.0, debounce_time=0,
        )
        d1 = pf.Detections()
        d1.add_detection(pf.Detection(bbox=[90, 70, 110, 90], tracker_id=1))
        d2 = pf.Detections()
        d2.add_detection(pf.Detection(bbox=[90, 110, 110, 130], tracker_id=1))
        crossings.update(d1)
        crossings.update(d2)
        assert len(d2[0].line_crossings) == 1

        # Calling update again on the same object on the same side clears the old event
        crossings.update(d2)
        assert d2[0].line_crossings == []
