from typing import List, Tuple, Union, Literal
from shapely.geometry import Polygon, Point, box

__all__ = ["validate_strategy", "get_anchor_position", "check_detection_in_region"]

# Valid strategy constants
STRATEGY_CENTER = "center"
STRATEGY_BOTTOM_CENTER = "bottom_center"
STRATEGY_TOP_LEFT = "top_left"
STRATEGY_TOP_RIGHT = "top_right"
STRATEGY_BOTTOM_LEFT = "bottom_left"
STRATEGY_BOTTOM_RIGHT = "bottom_right"
STRATEGY_TOP_CENTER = "top_center"
STRATEGY_LEFT_CENTER = "left_center"
STRATEGY_RIGHT_CENTER = "right_center"
STRATEGY_ANY_CORNER = "any_corner"
STRATEGY_ALL_CORNERS = "all_corners"
STRATEGY_OVERLAP = "overlap"
STRATEGY_CONTAINS = "contains"
STRATEGY_PERCENTAGE = "percentage"

# All valid strategy strings
# The strategies that name a single point of a box (what get_anchor_position returns).
POINT_STRATEGIES = {
    STRATEGY_CENTER,
    STRATEGY_BOTTOM_CENTER,
    STRATEGY_TOP_LEFT,
    STRATEGY_TOP_RIGHT,
    STRATEGY_BOTTOM_LEFT,
    STRATEGY_BOTTOM_RIGHT,
    STRATEGY_TOP_CENTER,
    STRATEGY_LEFT_CENTER,
    STRATEGY_RIGHT_CENTER,
}

VALID_STRATEGIES = {
    STRATEGY_CENTER,
    STRATEGY_BOTTOM_CENTER,
    STRATEGY_TOP_LEFT,
    STRATEGY_TOP_RIGHT,
    STRATEGY_BOTTOM_LEFT,
    STRATEGY_BOTTOM_RIGHT,
    STRATEGY_TOP_CENTER,
    STRATEGY_LEFT_CENTER,
    STRATEGY_RIGHT_CENTER,
    STRATEGY_ANY_CORNER,
    STRATEGY_ALL_CORNERS,
    STRATEGY_OVERLAP,
    STRATEGY_CONTAINS,
    STRATEGY_PERCENTAGE,
}


def validate_strategy(strategy: Union[str, List[str]]) -> Union[str, List[str]]:
    """Return `strategy` unchanged if every name is in `VALID_STRATEGIES`; otherwise raise `ValueError`."""
    if isinstance(strategy, (list, tuple)):
        for s in strategy:
            if s not in VALID_STRATEGIES:
                raise ValueError(
                    f"Invalid strategy '{s}'. "
                    f"Valid options are: {', '.join(sorted(VALID_STRATEGIES))}"
                )
        return strategy
    else:
        if strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Invalid strategy '{strategy}'. "
                f"Valid options are: {', '.join(sorted(VALID_STRATEGIES))}"
            )
        return strategy




def get_anchor_position(bbox: List[float], strategy: str) -> Tuple[float, float]:
    """Return `(x, y)` for one of the 9 point strategies on XYXY `bbox` (defaults to center)."""
    x1, y1, x2, y2 = bbox
    
    if strategy == STRATEGY_CENTER:
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    elif strategy == STRATEGY_BOTTOM_CENTER:
        return ((x1 + x2) / 2, y2)
    elif strategy == STRATEGY_TOP_LEFT:
        return (x1, y1)
    elif strategy == STRATEGY_TOP_RIGHT:
        return (x2, y1)
    elif strategy == STRATEGY_BOTTOM_LEFT:
        return (x1, y2)
    elif strategy == STRATEGY_BOTTOM_RIGHT:
        return (x2, y2)
    elif strategy == STRATEGY_TOP_CENTER:
        return ((x1 + x2) / 2, y1)
    elif strategy == STRATEGY_LEFT_CENTER:
        return (x1, (y1 + y2) / 2)
    elif strategy == STRATEGY_RIGHT_CENTER:
        return (x2, (y1 + y2) / 2)
    else:
        # Default to center if unknown
        return ((x1 + x2) / 2, (y1 + y2) / 2)




def check_detection_in_region(
    bbox: List[float],
    strategy: Union[str, List[str]],
    region: Polygon,
    overlap_threshold: float = 0.5,
    mode: Literal["any", "all"] = "all",
    prepared_region=None,
) -> bool:
    """Return whether XYXY `bbox` matches `strategy` (or list of strategies combined with `mode`) against `region`.

    `overlap_threshold` applies to `'percentage'`; pass `prepared_region=prep(region)` to accelerate repeated checks.
    """
    # Convert strategy to list of strings for uniform processing
    if isinstance(strategy, (list, tuple)):
        strategies_to_check = [validate_strategy(s) for s in strategy]
    else:
        strategies_to_check = [validate_strategy(strategy)]
    
    # Check each strategy
    results = []
    for single_strategy in strategies_to_check:
        result = _check_single_strategy(
            bbox, single_strategy, region, overlap_threshold, prepared_region=prepared_region
        )
        results.append(result)
    
    # Apply AND/OR logic
    if mode == "all":
        return all(results)
    else:  # mode == "any"
        return any(results)


def _check_single_strategy(
    bbox: List[float],
    strategy: str,
    region: Polygon,
    overlap_threshold: float = 0.5,
    prepared_region=None,
) -> bool:
    x1, y1, x2, y2 = bbox
    tester = prepared_region if prepared_region is not None else region

    # Check based on strategy (only allocate Shapely box for region strategies)
    if strategy == STRATEGY_CENTER:
        return tester.contains(Point((x1 + x2) / 2, (y1 + y2) / 2))

    elif strategy == STRATEGY_BOTTOM_CENTER:
        return tester.contains(Point((x1 + x2) / 2, y2))

    elif strategy == STRATEGY_TOP_LEFT:
        return tester.contains(Point(x1, y1))

    elif strategy == STRATEGY_TOP_RIGHT:
        return tester.contains(Point(x2, y1))

    elif strategy == STRATEGY_BOTTOM_LEFT:
        return tester.contains(Point(x1, y2))

    elif strategy == STRATEGY_BOTTOM_RIGHT:
        return tester.contains(Point(x2, y2))

    elif strategy == STRATEGY_TOP_CENTER:
        return tester.contains(Point((x1 + x2) / 2, y1))

    elif strategy == STRATEGY_LEFT_CENTER:
        return tester.contains(Point(x1, (y1 + y2) / 2))

    elif strategy == STRATEGY_RIGHT_CENTER:
        return tester.contains(Point(x2, (y1 + y2) / 2))

    elif strategy == STRATEGY_ANY_CORNER:
        corners = (Point(x1, y1), Point(x2, y1), Point(x1, y2), Point(x2, y2))
        return any(tester.contains(corner) for corner in corners)

    elif strategy == STRATEGY_ALL_CORNERS:
        corners = (Point(x1, y1), Point(x2, y1), Point(x1, y2), Point(x2, y2))
        return all(tester.contains(corner) for corner in corners)

    elif strategy == STRATEGY_OVERLAP:
        return tester.intersects(box(x1, y1, x2, y2))

    elif strategy == STRATEGY_CONTAINS:
        return tester.contains(box(x1, y1, x2, y2))

    elif strategy == STRATEGY_PERCENTAGE:
        bbox_poly = box(x1, y1, x2, y2)
        if tester.intersects(bbox_poly):
            intersection = region.intersection(bbox_poly)
            overlap_ratio = intersection.area / bbox_poly.area
            return overlap_ratio >= overlap_threshold
        return False
    else:
        return False
    