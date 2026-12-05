"""Class folders: `<class>/<image>`, optionally under `train/`, `val/` and `test/`."""

from pathlib import Path
from typing import List, Optional, Tuple

from pixelflow.classifications import Classification, Classifications

from .core import SPLIT_NAMES, Dataset, DatasetError, Item, image_size, list_images


def _subfolders(directory: Path) -> List[Path]:
    return sorted(p for p in directory.iterdir() if p.is_dir() and not p.name.startswith("."))


def looks_like(directory: Path) -> bool:
    return any(list_images(folder, recursive=False) for _, folder in _class_folders(directory))


def _class_folders(directory: Path) -> List[Tuple[Optional[str], Path]]:
    top = _subfolders(directory)
    if top and all(p.name.lower() in SPLIT_NAMES for p in top):
        return [(SPLIT_NAMES[split.name.lower()], folder) for split in top for folder in _subfolders(split)]
    return [(None, folder) for folder in top]


def read(path: Path) -> Dataset:
    if not path.is_dir():
        raise DatasetError(f"{path}: class folders are read from a directory")
    folders = _class_folders(path)
    if not folders:
        raise DatasetError(f"{path}: no class folders found (expected <class>/<image> or <split>/<class>/<image>)")

    classes = sorted({folder.name for _, folder in folders})
    index = {name: i for i, name in enumerate(classes)}
    items = []
    for split, folder in folders:
        class_id = index[folder.name]
        for image in list_images(folder, recursive=False):
            width, height = image_size(image)
            labels = Classifications([Classification(class_id=class_id, class_name=folder.name)])
            items.append(Item(image, width, height, split, labels))
    return Dataset(items, classes, format="folders")
