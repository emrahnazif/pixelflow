# Spotlight

<!--
summary: Dim, desaturate or blur the background while keeping detected objects bright and sharp with pf.annotate.spotlight.
label: Spotlight
keywords: pixelflow, spotlight, background dim, color pop, bokeh, background blur, annotate spotlight
-->

`pf.annotate.spotlight` tones down the background — darkening it, desaturating it for a
color-pop look, or defocusing it with portrait-style blur — while keeping every detected
object bright and sharp.

```python
import pixelflow as pf
from mayaku import from_pretrained

predictor = from_pretrained("mayaku-n-seg")
result = predictor("street.jpg")
detections = pf.from_mayaku(result, labels=predictor.class_names)
detections = detections.filter_by_confidence(0.5)
detections.masks_to_segments()

image = pf.read_image("street.jpg")
image = pf.annotate.spotlight(image, detections, dim=0.6, desaturate=1.0, feather=10)
pf.save_image("street-spotlight.jpg", image)
```

With `shape="auto"` (the default), each subject cutout follows `segments`, then `masks`,
else `bbox`. When `detections` is empty, the background styling is applied across the whole
frame so video never flashes bright on a dropped frame.

## Parameters

| Parameter | Default | |
|-----------|---------|---|
| `image` | | RGB image, drawn on in place |
| `detections` | | the `Detections` to keep highlighted |
| `dim` | `0.55` | how much to darken the background in `[0.0, 1.0]` |
| `desaturate` | `0.0` | how much to desaturate the background in `[0.0, 1.0]` (`1.0` = monochrome) |
| `blur` | `0` | background defocus blur radius in pixels (`0` disables blur) |
| `shape` | `"auto"` | `"auto"`, `"box"`, `"polygon"` or `"mask"` |
| `padding` | `0` | expand each cutout outward by this many pixels |
| `feather` | `0` | soft edge transition width in pixels (`0` = crisp edge) |
