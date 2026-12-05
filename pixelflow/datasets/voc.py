"""Pascal VOC: one XML file per image with `<size>` and an `<object>` per box."""

from pathlib import Path
from typing import Dict, List

from pixelflow.detections import Detections

from .core import Dataset, DatasetError, Item, image_size, labelled_detection, split_from_parts


def find_files(directory: Path) -> List[Path]:
    return sorted(p for p in directory.rglob("*.xml") if p.is_file())


def read(path: Path) -> Dataset:
    files = [path] if path.is_file() else find_files(path)
    if not files:
        raise DatasetError(f"{path}: no Pascal VOC .xml annotation file found")
    root = path.parent if path.is_file() else path
    splits = _image_sets(root)

    parsed = [(file, *_parse(file)) for file in files]
    # VOC has no class list: the names are those used, in alphabetical order for a stable class_id.
    classes = sorted({name for *_, objects in parsed for name, _, _, _ in objects})
    index = {name: i for i, name in enumerate(classes)}

    items = []
    for file, image, width, height, objects in parsed:
        detections = Detections()
        for name, bbox, difficult, where in objects:
            detections.add_detection(labelled_detection(
                where, bbox, bbox=bbox, class_id=index[name], class_name=name,
                metadata={"difficult": True} if difficult else None))
        split = splits.get(file.stem) or split_from_parts(file, root)
        items.append(Item(image, width, height, split, detections))
    return Dataset(items, classes, format="voc")


def _image_sets(root: Path) -> Dict[str, str]:
    """Splits from VOC's ImageSets/Main/{train,val,test}.txt, keyed by image stem."""
    splits: Dict[str, str] = {}
    folder = root / "ImageSets" / "Main"
    for split in ("train", "val", "test"):
        listing = folder / f"{split}.txt"
        if listing.is_file():
            for line in listing.read_text(encoding="utf-8").split():
                splits.setdefault(line, split)
    return splits


def _parse(file: Path):
    import xml.etree.ElementTree as ET  # only VOC needs it, so importing pixelflow does not pay for it

    try:
        tree = ET.parse(file).getroot()
    except ET.ParseError as error:
        raise DatasetError(f"{file} line {error.position[0]}: not valid XML ({error})") from None
    if tree.tag != "annotation":
        raise DatasetError(f"{file}: not a Pascal VOC file (root element is <{tree.tag}>, not <annotation>)")

    filename = (tree.findtext("filename") or "").strip()
    if not filename:
        raise DatasetError(f"{file}: <filename> is missing")
    image = _image_path(file, filename)

    try:
        width, height = int(float(tree.findtext("size/width"))), int(float(tree.findtext("size/height")))
    except (TypeError, ValueError):
        width = height = 0
    if width <= 0 or height <= 0:  # labelling tools sometimes write 0 x 0
        width, height = image_size(image)

    objects = []
    for number, obj in enumerate(tree.iter("object"), start=1):
        where = f"{file}: object {number}"
        name = (obj.findtext("name") or "").strip()
        if not name:
            raise DatasetError(f"{where}: <name> is missing")
        try:
            bbox = [float(obj.findtext(f"bndbox/{tag}")) for tag in ("xmin", "ymin", "xmax", "ymax")]
        except (TypeError, ValueError):
            raise DatasetError(f"{where} ({name}): <bndbox> needs numeric xmin, ymin, xmax, ymax") from None
        difficult = (obj.findtext("difficult") or "0").strip() == "1"
        objects.append((name, bbox, difficult, where))
    return image, width, height, objects


def _image_path(file: Path, filename: str) -> Path:
    here, parent = file.parent, file.parent.parent
    for folder in (here, parent / "JPEGImages", parent / "images", parent):
        if (folder / filename).is_file():
            return folder / filename
    return here / filename
