"""Dataset, Item and DatasetError, plus helpers shared by the format readers and writers."""

import os
import shutil
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple, Union

from PIL import Image

from pixelflow.classifications import Classifications
from pixelflow.detections import Detection, Detections, KeyPoint

__all__ = ["Dataset", "Item", "DatasetError"]

IMAGE_EXTENSIONS = frozenset((".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"))

# Folder names that mean a split. "valid" is what Roboflow exports call the validation set.
SPLIT_NAMES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}


class DatasetError(ValueError):
    """A dataset that cannot be read or written; the message names the file, the line or annotation id, and the problem."""


class Item:
    """One labelled image: its `image` path, pixel `width` and `height`, `split` and `labels`.

    `split` is `"train"`, `"val"`, `"test"` or `None`. `labels` is `Detections`, or
    `Classifications` for an image-level dataset. `name` is the file name `write` gives the
    image, such as `"IMG_0042.jpg"`; `None` keeps the name of the `image` file.
    """

    __slots__ = ("image", "width", "height", "split", "labels", "name")

    def __init__(self, image: Union[str, Path], width: int, height: int,
                 split: Optional[str] = None,
                 labels: Optional[Union[Detections, Classifications]] = None,
                 name: Optional[str] = None):
        self.image = Path(image)
        self.width = int(width)
        self.height = int(height)
        self.split = split
        self.labels = labels if labels is not None else Detections()
        if name is not None and (Path(name).name != name or name in ("", ".", "..") or "\\" in name):
            raise ValueError(f"name must be a file name without folders, got {name!r}")
        self.name = name

    def __repr__(self) -> str:
        name = f", name={self.name!r}" if self.name is not None else ""
        return (f"Item(image={str(self.image)!r}, width={self.width}, height={self.height}, "
                f"split={self.split!r}, labels={len(self.labels)}{name})")


class Dataset:
    """Labelled images with their class vocabulary.

    `classes` are the names in order, so a label's `class_id` is its position in the list.
    Pose datasets also carry `keypoint_names` and a `skeleton` of index pairs into them.
    `format` is the format it was read from, or `None` when built in code.
    """

    def __init__(self, items: Sequence[Item], classes: Sequence[str],
                 keypoint_names: Optional[Sequence[str]] = None,
                 skeleton: Optional[Sequence[Tuple[int, int]]] = None,
                 format: Optional[str] = None):
        self.items: List[Item] = list(items)
        self.classes: List[str] = [str(name) for name in classes]
        self.keypoint_names: Optional[List[str]] = (
            [str(name) for name in keypoint_names] if keypoint_names is not None else None)
        self.skeleton: Optional[List[Tuple[int, int]]] = (
            [(int(a), int(b)) for a, b in skeleton] if skeleton is not None else None)
        self.format = format

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[Item]:
        return iter(self.items)

    def __repr__(self) -> str:
        return (f"Dataset(format={self.format!r}, items={len(self.items)}, "
                f"classes={len(self.classes)})")


# --- helpers shared by the formats -------------------------------------------------------

def image_size(path: Path) -> Tuple[int, int]:
    """Return `(width, height)` from the image header without decoding the pixels."""
    try:
        with Image.open(path) as image:
            return image.size
    except FileNotFoundError:
        raise DatasetError(f"{path}: image file not found") from None
    except OSError as error:
        raise DatasetError(f"{path}: not a readable image ({error})") from None


def list_images(directory: Path, recursive: bool = True) -> List[Path]:
    """Every image file in (or under) `directory`, sorted, so items come out in a stable order."""
    return sorted(p for p in (directory.rglob("*") if recursive else directory.iterdir())
                  if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())


def labelled_detection(where: str, shown=None, **fields) -> Detection:
    """A `Detection` from a label file, raising instead of dropping a box with no area.

    `Detection` turns such a box into `None`, and `Detections` would then drop the label
    without a word. `shown` is the box as the file wrote it, for the message.
    """
    detection = Detection(**fields)
    if detection.bbox is None:
        box = f" {shown}" if shown is not None else ""
        raise DatasetError(f"{where}: box{box} has no area (width and height must be > 0)")
    return detection


def keypoint_from_flag(x: float, y: float, flag: float, id: int, names) -> Optional[KeyPoint]:
    """A keypoint from a COCO/YOLO `(x, y, v)` triplet: `None` for v=0 (not labelled), occluded for v=1."""
    if flag == 0:
        return None
    return KeyPoint(x, y, id=id, name=names[id] if names else None, visible=flag == 2)


def visibility_flag(keypoint: KeyPoint) -> int:
    """The COCO/YOLO `v` of a labelled keypoint: 1 when occluded, else 2 (visible or unknown)."""
    return 1 if keypoint.visible is False else 2


def split_from_parts(path: Path, root: Path) -> Optional[str]:
    """The split named by a folder between `root` and `path`, if any."""
    try:
        parts = path.relative_to(root).parts[:-1]
    except ValueError:
        parts = path.parts[:-1]
    for part in parts:
        if part.lower() in SPLIT_NAMES:
            return SPLIT_NAMES[part.lower()]
    return None


def check_class_ids(dataset: Dataset) -> None:
    """Raise on any label whose `class_id` is not a position in `dataset.classes`."""
    for item in dataset.items:
        for index, label in enumerate(item.labels):
            class_id = label.class_id
            if not isinstance(class_id, int) or isinstance(class_id, bool) \
                    or not 0 <= class_id < len(dataset.classes):
                raise DatasetError(
                    f"{item.image}: label {index} has class_id {class_id!r}, but the dataset "
                    f"has {len(dataset.classes)} classes (class_id must be 0..{len(dataset.classes) - 1})")


def output_names(items: Sequence[Item]) -> List[str]:
    """A file name per item, unique by stem within its split, keeping the item's name where free."""
    taken = set()
    names = []
    for item in items:
        wanted = Path(item.name) if item.name is not None else item.image
        stem, suffix, n = wanted.stem, wanted.suffix, 1
        # The stem must be unique, not just the name: a.jpg and a.png would share a.txt in YOLO.
        while (item.split, stem.lower()) in taken:
            stem = f"{wanted.stem}_{n}"
            n += 1
        taken.add((item.split, stem.lower()))
        names.append(stem + suffix)
    return names


def check_detections(dataset: Dataset, format: str) -> None:
    """Raise unless every item is labelled with `Detections`, which `format` stores."""
    for item in dataset.items:
        if not isinstance(item.labels, Detections):
            raise DatasetError(
                f"{item.image}: labels are {type(item.labels).__name__}, but {format} stores "
                "Detections (boxes, polygons, keypoints)")


def keypoint_count(dataset: Dataset) -> int:
    """How many keypoint slots each object has: the names, else the highest id used plus one."""
    used = max((kp.id for item in dataset.items for label in item.labels
                for kp in label.keypoints or []), default=-1)
    if dataset.keypoint_names is None:
        return used + 1
    if used >= len(dataset.keypoint_names):
        raise DatasetError(
            f"a keypoint has id {used}, but the dataset has {len(dataset.keypoint_names)} "
            "keypoint_names")
    return len(dataset.keypoint_names)


def copy_image(item: Item, destination: Path, link: bool = False) -> None:
    if not item.image.is_file():
        raise DatasetError(f"{item.image}: image file not found, so it cannot be copied to {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if link:
        try:
            os.link(item.image, destination)
            return
        except OSError:  # another filesystem, or one without hardlinks: copy instead
            pass
    shutil.copyfile(item.image, destination)
