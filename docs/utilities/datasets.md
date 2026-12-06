# Read and write labelled datasets

<!--
summary: Read COCO, YOLO, Pascal VOC and class-folder datasets as Detections and Classifications, and write datasets as COCO or YOLO, with pf.datasets.
label: Datasets
keywords: pixelflow, dataset, coco, yolo, pascal voc, annotations
-->

A labelled dataset is the same thing as a model's result, written by a person and saved to
disk: boxes, outlines and keypoints for each image. `pf.datasets` reads the common formats into
`Detections` (or `Classifications` for class folders), so the filters and drawing functions you
use on model results work on labels too. It also writes datasets, to convert from one format to
another or to save model results as labels.

## Read a dataset

```python
import pixelflow as pf

dataset = pf.datasets.read("datasets/street-objects")
print(dataset.format, len(dataset), dataset.classes[:3])

item = dataset.items[0]
print(item.image, item.width, item.height, item.split, len(item.labels))
```

`read` finds the format by itself: a YOLO `data.yaml`, COCO `.json` files, Pascal VOC `.xml`
files, or `<class>/<image>` folders. When a folder could be more than one of these, it asks you
to say which: `pf.datasets.read(path, format="coco")`. The formats are `"coco"`, `"yolo"`,
`"voc"` and `"folders"`. You can also pass the file itself, such as `data.yaml` or one split's
`.json`.

To ask whether a path holds a dataset at all, before reading it, use `detect`. It returns the
format, or `None` when nothing there looks like a dataset:

```python
import pixelflow as pf

format = pf.datasets.detect("uploads/street-photos")
if format is None:
    print("plain images, no labels")
else:
    dataset = pf.datasets.read("uploads/street-photos", format=format)
```

This keeps "there are no labels here", which is normal for a folder of photos, apart from "these
labels are broken", which `read` reports as a `DatasetError`. `detect` raises only when the path
does not exist or matches more than one format. Any folder of image subfolders counts as class
folders, so an app that never imports classification datasets can treat `"folders"` like `None`.

A `Dataset` holds:

| Attribute | What it holds |
|-----------|---------------|
| `items` | One `Item` per image, with `image` (its path), `width`, `height`, `split`, `labels`, and `name`, the file name `write` gives it (`None` keeps the image's own) |
| `classes` | The class names in order. A label's `class_id` is its position in this list |
| `keypoint_names`, `skeleton` | For pose datasets: the keypoint names, and the pairs of keypoint numbers joined by a line |
| `format` | The format it was read from, or `None` for a dataset built in code |

`split` is `"train"`, `"val"`, `"test"` or `None`, taken from the dataset's own split lists or
folder names (a `valid` folder becomes `"val"`). Labels are `Detections`, with `confidence` set
to `None` because a person wrote them, not a model. Class folders give `Classifications`
instead, one per image.

Reading decodes no pixels: sizes come from the annotations, or from the image file's header
when the format does not store them (YOLO and class folders). On an Apple Silicon laptop, reading a
COCO split of 23,544 images and 171,238 polygons takes about 2.5 seconds.

## Check labels by drawing them

Labels are `Detections`, so the drawing functions work on them as they are:

```python
import pixelflow as pf

dataset = pf.datasets.read("datasets/street-objects")
item = dataset.items[0]

image = pf.read_image(item.image)
image = pf.annotate.polygon(image, item.labels)
image = pf.annotate.label(image, item.labels)
pf.save_image("labels-check.jpg", image)
```

An object split into parts, such as a car behind a lamp post, is labelled with several
polygons. All of them are kept in `segments`, one polygon per part, and `polygon` draws them all.

## Write a dataset

`write` saves the labels in the format you name and copies the images next to them, into a new
or empty folder. To convert a COCO dataset to YOLO:

```python
import pixelflow as pf

dataset = pf.datasets.read("datasets/street-objects")
pf.datasets.write(dataset, "datasets/street-objects-yolo", format="yolo")
```

The YOLO folder gets `data.yaml`, `images/<split>/` and `labels/<split>/`, with coordinates
normalised by each image's width and height. COCO gets one `_annotations.coco.json` per split,
in the split's folder next to its images.

To save a model's results as labels, build the items yourself. Here Mayaku labels a folder of
photos, keeping its confident detections:

```python
from pathlib import Path

import pixelflow as pf
from mayaku import from_pretrained

predictor = from_pretrained("mayaku-n-det")
items = []
for path in sorted(Path("photos").glob("*.jpg")):
    image = pf.read_image(path)
    result = predictor(image[:, :, ::-1])  # Mayaku reads arrays as BGR
    detections = pf.from_mayaku(result, labels=predictor.class_names)
    detections = detections.filter_by_confidence(0.5)
    height, width = image.shape[:2]
    items.append(pf.datasets.Item(path, width, height, "train", detections))

dataset = pf.datasets.Dataset(items, classes=predictor.class_names)
pf.datasets.write(dataset, "datasets/photos-coco", format="coco")
```

Each `class_id` must be a position in `classes`. `write` checks this before writing anything
and names the image and label that break it.

Each image is written under its own file name. When images are stored under other names, such
as a hash in a media store, give each item the name to write instead:

```python
item = pf.datasets.Item("media/3f/3f9a01.jpg", 1920, 1080, "train", detections, name="IMG_0042.jpg")
```

Two images with the same name in one split get `_1`, `_2` added, so no file overwrites another.

`write` copies the images. To export next to the source without doubling the disk space, pass
`link=True`: each image is then a hardlink to the source file, or a copy where a link cannot be
made, such as on another disk. A linked image is the same file as its source, so editing one in
place changes the other.

```python
pf.datasets.write(dataset, "datasets/street-objects-yolo", format="yolo", link=True)
```

## When reading fails

A dataset that cannot be read raises `pf.datasets.DatasetError`, a `ValueError` whose message
says where the problem is and what it is, so it can be fixed from the message alone:

```text
datasets/street-objects-yolo/labels/train/000123.txt line 3: class 7 but data.yaml has 5 names (class must be 0..4)
datasets/street-objects/train/_annotations.coco.json: annotation 4521: box [312, 80, 0, 14] has no area (width and height must be > 0)
```

Nothing is skipped quietly: a box with no area, a polygon with an odd count of numbers or a
class that is not in the class list stops the read. An image without a YOLO label file is read
as an image with no objects, which is what YOLO means by it.

## What each format keeps

| | COCO | YOLO | Pascal VOC | Class folders |
|---|---|---|---|---|
| Read / write | both | both | read | read |
| Boxes | yes | yes | yes | |
| Polygons, several per object | yes | one outline per object | | |
| Keypoints with visibility | yes | yes | | |
| Crowd masks (RLE) | yes, in `masks` | | | |
| Image-level class | | | | yes |

- **COCO** category ids can be any numbers. They are sorted, and `class_id` is the position in
  that order, so `classes[class_id]` is always the name. A crowd annotation comes back as a
  raster mask in `masks`, with `metadata={"iscrowd": True}`, and is written back the same way.
  Keypoints marked "not labelled" (visibility 0) are left out. Occluded ones have
  `visible=False`, visible ones `visible=True`.
- **YOLO** stores one outline per object. When you write an object with several polygons, they
  are joined into one outline by zero-width bridges, as YOLO's own converters do, so the filled
  shape is the same. A polygon line carries no box: when it is read, the box is the polygon's
  extent. A YOLO line with four corners (an oriented box) is read as a four-point polygon,
  which is how `pf.from_ultralytics` stores oriented boxes too. A pose dataset writes boxes and
  keypoints only, because YOLO pose has no outline.
- **Pascal VOC** has no class list. The classes are the names used, sorted alphabetically.
  `difficult` objects get `metadata={"difficult": True}`.
- **Class folders** are `<class>/<image>`, or `<split>/<class>/<image>` under `train`, `val`
  and `test` folders.
