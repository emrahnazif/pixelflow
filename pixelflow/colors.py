# RGB format — all color tuples are (R, G, B)
# Scientifically chosen for maximum perceptual distinction
# Ordered to maximize distinction between adjacent colors

DEFAULT_PALETTE = [
    (255, 127, 14),  # Vivid Orange
    (31, 119, 180),  # Strong Blue
    (44, 160, 44),   # Green
    (214, 39, 40),   # Vivid Red
    (148, 103, 189), # Purple
    (140, 86, 75),   # Brown
    (227, 119, 194), # Pink
    (127, 127, 127), # Gray
    (188, 189, 34),  # Olive
    (23, 190, 207),  # Cyan
    (255, 187, 120), # Light Orange
    (174, 199, 232), # Light Blue
    (152, 223, 138), # Light Green
    (255, 152, 150), # Light Red
    (197, 176, 213), # Light Purple
    (196, 156, 148), # Light Brown
    (247, 182, 210), # Light Pink
    (199, 199, 199), # Light Gray
    (219, 219, 141), # Light Olive
    (158, 218, 229), # Light Cyan
]

# High contrast palette for better visibility
VIBRANT_PALETTE = [
    (255, 0, 0),     # Pure Red
    (0, 255, 0),     # Pure Green
    (0, 0, 255),     # Pure Blue
    (255, 255, 0),   # Yellow
    (255, 0, 255),   # Magenta
    (0, 255, 255),   # Cyan
    (255, 128, 0),   # Orange
    (128, 0, 255),   # Purple
    (0, 255, 128),   # Lime
    (128, 128, 0),   # Olive
    (128, 0, 128),   # Maroon
    (0, 128, 128),   # Teal
    (64, 224, 208),  # Turquoise
    (250, 128, 114), # Salmon
    (255, 215, 0),   # Gold
    (255, 105, 180), # Hot Pink
    (0, 191, 255),   # Deep Sky Blue
    (50, 205, 50),   # Lime Green
    (255, 20, 147),  # Deep Pink
    (255, 140, 0),   # Dark Orange
]

# Soft pastel colors for subtle annotations
PASTEL_PALETTE = [
    (255, 195, 203), # Pastel Red
    (203, 255, 195), # Pastel Green
    (195, 203, 255), # Pastel Blue
    (255, 255, 195), # Pastel Yellow
    (255, 195, 255), # Pastel Magenta
    (195, 255, 255), # Pastel Cyan
    (255, 225, 195), # Pastel Orange
    (225, 195, 255), # Pastel Purple
    (195, 255, 225), # Pastel Lime
    (214, 234, 248), # Pastel Sky
    (250, 219, 216), # Pastel Rose
    (253, 235, 208), # Pastel Peach
    (210, 234, 222), # Pastel Mint
    (239, 224, 255), # Pastel Lavender
    (255, 245, 215), # Pastel Cream
    (230, 244, 241), # Pastel Teal
    (255, 239, 213), # Pastel Apricot
    (241, 238, 252), # Pastel Periwinkle
    (255, 250, 230), # Pastel Beige
    (240, 255, 240), # Pastel Honeydew
]

# Palette dictionary for easy selection
PALETTES = {
    'default': DEFAULT_PALETTE,
    'vibrant': VIBRANT_PALETTE,
    'pastel': PASTEL_PALETTE
}


def _get_color_for_prediction(prediction, colors_override=None, palette='default'):
    """
    Ultra-fast color assignment for predictions.

    Args:
        prediction: Object with class_id attribute
        colors_override: Optional list of RGB color tuples (highest priority)
        palette: Palette name ('default', 'vibrant', 'pastel') - ignored if colors_override is provided

    Returns:
        RGB color tuple for the prediction
    """
    active = colors_override if colors_override else PALETTES.get(palette, DEFAULT_PALETTE)

    # class_id is optional on Detection, and callers may set it to a string or
    # leave it None (from_sam, hand-built boxes). Neither should raise on
    # annotation.
    class_id = prediction.class_id
    if class_id is None:
        return active[0]
    if isinstance(class_id, str):
        # Deterministic across runs, unlike hash() which is seed-randomised.
        class_id = sum(class_id.encode("utf-8"))

    return active[class_id % len(active)]


def _color_for_id(key) -> tuple:
    """A distinct, stable RGB color for an id such as a zone or line id.

    Integer ids step the hue by the golden ratio, so ids 0, 1, 2... get well-separated
    colors; other ids go through a stable checksum (Python's ``hash`` of a string changes
    between runs).
    """
    import colorsys
    import zlib
    seed = key if isinstance(key, int) else zlib.crc32(str(key).encode())
    hue = (seed * 0.618033988749895) % 1.0
    return tuple(int(c * 255) for c in colorsys.hsv_to_rgb(hue, 0.8, 0.9))
