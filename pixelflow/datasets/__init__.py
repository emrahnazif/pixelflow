"""Read and write labelled datasets (COCO, YOLO, Pascal VOC, class folders) as Detections and Classifications."""

import gc
from pathlib import Path
from typing import Optional, Union

from . import coco, folders, voc, yolo
from .core import Dataset, DatasetError, Item, check_class_ids, check_detections

__all__ = ["detect", "read", "write", "Dataset", "Item", "DatasetError"]

READERS = {"coco": coco.read, "yolo": yolo.read, "voc": voc.read, "folders": folders.read}
WRITERS = {"coco": coco.write, "yolo": yolo.write}


def read(path: Union[str, Path], format: Optional[str] = None) -> Dataset:
    """Read the dataset at `path`, detecting its format unless `format` is given.

    `format` is `"coco"`, `"yolo"`, `"voc"` or `"folders"`. Raises `DatasetError` naming the
    file and line or annotation at fault.
    """
    path = Path(path)
    if format is None:
        format = detect(path)
        if format is None:
            raise DatasetError(
                f"{path}: no dataset found (looked for a YOLO data.yaml, COCO .json, Pascal VOC "
                ".xml, or <class>/<image> folders)")
    elif not path.exists():
        raise DatasetError(f"{path}: no such file or directory")
    elif format not in READERS:
        raise ValueError(f"format must be one of {sorted(READERS)}, got {format!r}")
    # A read builds millions of small acyclic lists (polygon points), and the cyclic collector
    # rescanning them took about 60% of the time on a large COCO file. None of them can leak.
    enabled = gc.isenabled()
    gc.disable()
    try:
        return READERS[format](path)
    finally:
        if enabled:
            gc.enable()


def write(dataset: Dataset, path: Union[str, Path], format: str, link: bool = False) -> None:
    """Write `dataset` and copies of its images to the new or empty directory `path`.

    `format` is `"coco"` or `"yolo"`; YOLO coordinates are normalised by each item's size.
    `link=True` hardlinks each image instead of copying it, and copies where a link cannot be
    made (another filesystem). A linked image shares its bytes with the source file.
    """
    if format not in WRITERS:
        raise ValueError(f"format must be one of {sorted(WRITERS)}, got {format!r}")
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        # Writing over an old export would leave its stale label files beside the new ones.
        raise DatasetError(f"{path}: already exists and is not an empty directory")
    # Checked before anything is written, for every format alike.
    check_detections(dataset, format.upper())
    check_class_ids(dataset)
    WRITERS[format](dataset, path, link)


def detect(path: Union[str, Path]) -> Optional[str]:
    """Return the format of the dataset at `path` (`"coco"`, `"yolo"`, `"voc"`, `"folders"`), or `None`.

    `None` means nothing there looks like a dataset, such as a plain image folder. Raises
    `DatasetError` only when `path` does not exist or matches several formats.
    """
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"{path}: no such file or directory")
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".json":
            return "coco" if _looks_like_coco(path) else None
        return {".yaml": "yolo", ".yml": "yolo", ".xml": "voc"}.get(suffix)

    found = []
    if yolo.find_config(path):
        found.append("yolo")
    if any(_looks_like_coco(file) for file in coco.find_files(path)):
        found.append("coco")
    if next(path.rglob("*.xml"), None) is not None:
        found.append("voc")
    if len(found) > 1:
        raise DatasetError(f"{path}: looks like more than one format ({', '.join(found)}); pass format=")
    if found:
        return found[0]
    # Every format keeps images in folders, so class folders are only the answer when nothing else is.
    return "folders" if folders.looks_like(path) else None


def _looks_like_coco(file: Path) -> bool:
    with open(file, "rb") as handle:
        head = handle.read(1 << 16)
    return b'"images"' in head or b'"categories"' in head
