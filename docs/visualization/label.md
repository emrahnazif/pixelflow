# Label

<!--
summary: Write each detection's class, confidence, tracker id or any text next to its box, with pf.annotate.label and format templates.
label: Label
keywords: pixelflow, draw labels, class name, confidence, annotate label, text template
-->

`pf.annotate.label` writes text on a colored background next to each box. Without other
arguments it writes the class name and the confidence, such as `Person: 0.84`.

```python
import pixelflow as pf
from mayaku import from_pretrained

predictor = from_pretrained("mayaku-n-det")
result = predictor("street.jpg")
detections = pf.from_mayaku(result, labels=predictor.class_names)
detections = detections.filter_by_confidence(0.5)

image = pf.read_image("street.jpg")
image = pf.annotate.box(image, detections)
image = pf.annotate.label(image, detections, "{class_name} {confidence:.0%}")
pf.save_image("street-labels.jpg", image)
```

![Boxes with labels such as "Person 84%" and "Motorcycle 56%" above them in a street photo](/docs/assets/annotate-label.jpg)

## Choose the text

The third argument, `texts`, sets what each label says:

| `texts` | Each label says |
|---------|-----------------|
| `None` (default) | the detection's `text` if it has one (OCR, captions), else its `class_name`, then its confidence: `Person: 0.84` |
| a template string | the template filled with each detection's fields |
| a list of strings | the string at the same position: one per detection |

A template is a Python format string. It can use `{class_name}`, `{confidence}`, `{class_id}`,
`{tracker_id}`, `{text}` and `{bbox}`, with the usual format options: `{confidence:.0%}` gives
`84%`. A field the detection does not have prints as `None`.

Add `\n` for a label on several lines, for example with the tracker id from a
[video](/docs/tracking/tracker.md):

```python
image = pf.annotate.label(image, detections, "#{tracker_id}\n{class_name}")
```

## Where labels go

`position` places the label against the box: `"top_left"` (default), `"top_center"`,
`"top_right"`, `"left_center"`, `"center"`, `"right_center"`, `"bottom_left"`, `"bottom_center"`
or `"bottom_right"` (`"center_left"` and `"center_right"` are also accepted as aliases). Top
labels sit just above the box and bottom labels just below it.

Labels are clamped inside the image edges so a top label on a box at `y = 0` stays readable
instead of being cut off. Set `smart_position=True` in dense scenes so labels try alternate
box anchors and small vertical nudges to avoid overlapping already-placed labels.

## Fonts and pill styles

`font` accepts any of the seven bundled Unicode fonts in `pf.annotate.AVAILABLE_FONTS` —
`"sans"` (default, Inter), `"mono"` (JetBrains Mono), `"condensed"` (Barlow Condensed),
`"cyber"` (Oxanium), `"playful"` (Fredoka), `"pixel"` (Press Start 2P), and `"comic"`
(Bangers) — as well as a path to any `.ttf` or `.otf` file, or `"hershey"` for OpenCV's
legacy stroke font.

```python
image = pf.annotate.label(
    image,
    detections,
    font="mono",
    border_radius=6,
    blur_bg=True,
    smart_position=True,
)
```

## Parameters

| Parameter | Default | |
|-----------|---------|---|
| `image` | | RGB image, drawn on in place |
| `detections` | | the `Detections` to label |
| `texts` | `None` | what each label says (see above) |
| `position` | `"top_left"` | where the label goes against the box |
| `font_scale` | from the image size | legacy text scale (ignored when `font_size` is set) |
| `padding` | `6` | horizontal pixels between the text and the pill edge |
| `line_spacing` | `2` | extra pixels between lines |
| `bg_color` | from `colors`/`palette` | one RGB color for every label's background |
| `text_color` | `None` | RGB color of the text; `None` picks dark or white from `bg_color` luminance |
| `colors` | `None` | custom list of RGB colors to match `box` or `mask` |
| `palette` | `"default"` | `"default"`, `"vibrant"` or `"pastel"` (ignored if `colors` or `bg_color` is set) |
| `color_by` | `"class"` | `"class"`, `"track"` or `"instance"` (ignored if `bg_color` is set) |
| `font` | `"sans"` | built-in font name, `"hershey"`, or path to a `.ttf`/`.otf` file |
| `font_size` | from the image size | text height in pixels |
| `border_radius` | `4` | corner radius in pixels (`0` for sharp corners) |
| `bg_opacity` | `1.0` (`0.55` with `blur_bg`) | background opacity in `[0.0, 1.0]` |
| `blur_bg` | `False` | frosted-glass blur behind each label pill |
| `smart_position` | `False` | avoid overlapping already-placed labels |

When `bg_color` is left as `None`, the background follows the same `colors`, `palette` and
`color_by` rules as [box](/docs/visualization/box.md) and the other annotators.
