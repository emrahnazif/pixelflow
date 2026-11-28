import numpy as np


# Adaptive sizing cache and configuration
_adaptive_cache = {}
ADAPTIVE_SCALE_MULTIPLIER = 1.0


def _get_adaptive_params(image: np.ndarray) -> dict:
    shape_key = image.shape[:2]  # (height, width) as cache key
    
    if shape_key in _adaptive_cache:
        return _adaptive_cache[shape_key]
    
    # Calculate once per unique resolution
    height, width = shape_key
    # Base scale normalized around 1000x1000 images
    base_scale = np.sqrt(width * height) / 1000 * ADAPTIVE_SCALE_MULTIPLIER
    
    params = {
        'thickness': max(1, int(base_scale * 3)),
        'font_scale': max(0.3, base_scale * 0.6),
        'font_thickness': max(1, int(base_scale * 2.5)),
        'padding': max(2, int(base_scale * 8)),
        'margin': max(1, int(base_scale * 3)),
        'text_offset': max(10, int(base_scale * 25)),
        'blur_kernel': max(3, int(base_scale * 25)) | 1,  # ensure odd number
        'pixel_size': max(2, int(base_scale * 10)),
        'corner_radius': max(0, int(base_scale * 8)),
        'shadow_offset': max(1, int(base_scale * 3)),
    }
    
    _adaptive_cache[shape_key] = params
    return params


def _meets_confidence(keypoint, min_confidence: float) -> bool:
    return keypoint.confidence is None or keypoint.confidence >= min_confidence


def _caption_with_score(caption: str | None, confidence: float | None) -> str:
    score = f"{confidence:.2f}" if confidence is not None else ''
    return ': '.join(part for part in (caption, score) if part)
