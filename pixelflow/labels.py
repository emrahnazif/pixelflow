__all__ = ["get_label_info", "build_name_index"]


def get_label_info(labels, class_id):
    """Resolve `(class_name, kp_names)` for `class_id` from `list[str]`, `dict[int, str]`, or `list[dict]`."""
    if labels is None or class_id is None:
        return None, None

    # Rich label format: List[dict] with "id"/"name" keys
    if isinstance(labels, list) and labels and isinstance(labels[0], dict):
        for label in labels:
            if label["id"] == class_id:
                name = label["name"]
                kp_names = [kp["name"] for kp in label.get("keypoints", [])] or None
                return name, kp_names
        return None, None

    # Dict format: {int: str}
    if isinstance(labels, dict):
        return labels.get(class_id), None

    # Simple list format: ["person", "car"]
    if isinstance(labels, list) and class_id < len(labels):
        return labels[class_id], None

    return None, None


def build_name_index(labels):
    """Build an `{id: name}` dict from `list[str]`, `dict[int, str]`, or `list[dict]`, or return `None`."""
    if labels is None:
        return None

    # Rich label format: List[dict] with "id"/"name" keys
    if isinstance(labels, list) and labels and isinstance(labels[0], dict):
        return {label["id"]: label["name"] for label in labels}

    # Dict format is already the index.
    if isinstance(labels, dict):
        return labels

    # Simple list format: position is the id
    if isinstance(labels, list):
        return dict(enumerate(labels))

    return None
