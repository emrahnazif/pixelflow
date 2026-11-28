from shapely.geometry import Polygon, Point, box
from shapely.prepared import prep
from typing import List, Optional, Tuple, Dict, Any, Literal, Union
import numpy as np
from .strategies import validate_strategy, check_detection_in_region


class Zone:
    """Polygon detection zone with configurable trigger strategy and entry counts."""

    def __init__(
        self,
        polygon: Union[List[Tuple[float, float]], np.ndarray],
        zone_id: Union[int, str],
        name: str = "",
        color: Optional[Tuple[int, int, int]] = None,
        trigger_strategy: Union[str, List[str]] = "center",
        overlap_threshold: float = 0.5,
        mode: Literal["any", "all"] = "all",
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        # Convert polygon to Shapely Polygon (prepared copy speeds up repeated queries)
        if isinstance(polygon, np.ndarray):
            polygon = polygon.tolist()
        self.polygon = Polygon(polygon)
        self._prepared_polygon = prep(self.polygon)
        
        self.zone_id = zone_id
        self.name = name or f"Zone {zone_id}"
        self.color = color or self._generate_color(zone_id)
        
        # Trigger configuration
        if trigger_strategy is None:
            trigger_strategy = "center"
        self.trigger_strategy = validate_strategy(trigger_strategy)
        self.overlap_threshold = max(0.0, min(1.0, overlap_threshold))
        self.mode = mode
        
        # Metadata for custom use cases
        self.metadata = metadata or {}
        
        # Statistics
        self.current_count = 0
        self.total_entered = 0
        self._tracked_ids = set()
    
    def _generate_color(self, zone_id: Union[int, str]) -> Tuple[int, int, int]:
        from .colors import _color_for_id
        return _color_for_id(zone_id)

    def check_detection(self, bbox: List[float], tracker_id: Optional[int] = None) -> bool:
        """Return whether XYXY `bbox` satisfies this zone's trigger strategy.

        When `tracker_id` is given, increments `total_entered` once per unique ID.
        """
        # Use centralized strategy logic
        in_zone = check_detection_in_region(
            bbox,
            self.trigger_strategy,
            self.polygon,
            self.overlap_threshold,
            self.mode,
            prepared_region=self._prepared_polygon,
        )
        
        # Update tracking if object is in zone
        if in_zone and tracker_id is not None:
            if tracker_id not in self._tracked_ids:
                self._tracked_ids.add(tracker_id)
                self.total_entered += 1
        
        return in_zone
    
    def reset_counts(self) -> None:
        """Reset `current_count`, `total_entered`, and seen tracker IDs."""
        self.current_count = 0
        self.total_entered = 0
        self._tracked_ids.clear()


class Zones:
    """Manager for multiple `Zone` instances that updates `Detections` with zone membership and counts."""

    def __init__(self) -> None:
        self.zones: List[Zone] = []
        self._zone_dict: Dict[Union[int, str], Zone] = {}

    def add_zone(
        self,
        polygon: Union[List[Tuple[float, float]], np.ndarray],
        zone_id: Optional[Union[int, str]] = None,
        name: str = "",
        color: Optional[Tuple[int, int, int]] = None,
        trigger_strategy: Union[str, List[str]] = "center",
        overlap_threshold: float = 0.5,
        mode: Literal["any", "all"] = "all",
        metadata: Optional[Dict[str, Any]] = None
    ) -> Zone:
        """Create and register a `Zone`; auto-assigns an integer `zone_id` when omitted.

        Raises `ValueError` if `zone_id` already exists or `trigger_strategy` is invalid.
        """
        # Auto-generate zone_id if not provided
        if zone_id is None:
            zone_id = len(self.zones)
            while zone_id in self._zone_dict:
                zone_id += 1
        
        # Check for duplicate zone_id
        if zone_id in self._zone_dict:
            raise ValueError(f"Zone with ID {zone_id} already exists")
        
        # Create zone
        zone = Zone(
            polygon=polygon,
            zone_id=zone_id,
            name=name,
            color=color,
            trigger_strategy=trigger_strategy,
            overlap_threshold=overlap_threshold,
            mode=mode,
            metadata=metadata
        )
        
        # Add to manager
        self.zones.append(zone)
        self._zone_dict[zone_id] = zone
        
        return zone
    
    def remove_zone(self, zone_id: Union[int, str]) -> None:
        """Remove a zone by ID (no-op if not present)."""
        if zone_id in self._zone_dict:
            zone = self._zone_dict.pop(zone_id)
            self.zones.remove(zone)

    def get_zone(self, zone_id: Union[int, str]) -> Optional[Zone]:
        """Return the `Zone` with `zone_id`, or `None` if not found."""
        return self._zone_dict.get(zone_id)

    def update(self, results, strategy: Optional[Union[str, List[str]]] = None):
        """Evaluate every detection against all zones, updating `detection.zones`/`zone_names` in-place.

        Pass `strategy` to override every zone's own `trigger_strategy` for this call.
        """
        # Validate override strategy if provided
        if strategy is not None:
            strategy = validate_strategy(strategy)
        
        # Reset current counts for all zones
        for zone in self.zones:
            zone.current_count = 0
        
        # Check each detection against all zones
        for detection in results.detections:
            if detection.bbox is None:
                continue
            
            # Find which zones this detection is in
            zones_in = []
            zone_names = []
            
            for zone in self.zones:
                # Use override strategy or zone's own strategy
                detection_strategy = strategy if strategy is not None else zone.trigger_strategy
                
                # Check if detection is in zone using the strategy
                in_zone = check_detection_in_region(
                    detection.bbox,
                    detection_strategy,
                    zone.polygon,
                    zone.overlap_threshold,
                    zone.mode,
                    prepared_region=zone._prepared_polygon,
                )
                
                if in_zone:
                    # Update tracking if object is in zone
                    if detection.tracker_id is not None:
                        if detection.tracker_id not in zone._tracked_ids:
                            zone._tracked_ids.add(detection.tracker_id)
                            zone.total_entered += 1
                    
                    zones_in.append(zone.zone_id)
                    zone_names.append(zone.name)
                    zone.current_count += 1
            
            # Update detection with zone information
            detection.zones = zones_in
            detection.zone_names = zone_names
        
        return results
    
    def get_zone_counts(self) -> Dict[Union[int, str], int]:
        """Return `{zone_id: current_count}` for all managed zones."""
        return {zone.zone_id: zone.current_count for zone in self.zones}

    def get_zone_stats(self) -> Dict[Union[int, str], Dict[str, Any]]:
        """Return per-zone dicts with `name`, `current_count`, `total_entered`, `trigger_strategy`, and `metadata`."""
        stats = {}
        for zone in self.zones:
            stats[zone.zone_id] = {
                'name': zone.name,
                'current_count': zone.current_count,
                'total_entered': zone.total_entered,
                'trigger_strategy': zone.trigger_strategy,
                'metadata': zone.metadata
            }
        return stats

    def filter_by_zones(self, results, zone_ids: List[Union[int, str]], exclude: bool = False):
        """Return a new `Detections` containing items in (or excluded from) `zone_ids`."""
        from pixelflow.detections import Detections, Detection

        filtered = Detections()

        for detection in results.detections:
            if not hasattr(detection, 'zones') or detection.zones is None:
                # If no zone info, include if we're excluding
                if exclude:
                    filtered.detections.append(detection)
            else:
                # Check if detection is in any of the specified zones
                in_specified_zones = any(z in zone_ids for z in detection.zones)

                if (in_specified_zones and not exclude) or (not in_specified_zones and exclude):
                    filtered.detections.append(detection)

        return filtered

    def clear_zones(self) -> None:
        """Remove all zones from the manager."""
        self.zones.clear()
        self._zone_dict.clear()

    def reset_all_counts(self) -> None:
        """Reset statistics on every managed zone."""
        for zone in self.zones:
            zone.reset_counts()