from typing import Any, Optional

from pixelflow.arrays import to_numpy
from pixelflow.labels import build_name_index

__all__ = [
    "from_scores",
    "from_ultralytics_classification",
]


def from_scores(scores, class_ids=None, labels=None):
    """Convert a 1D score vector (NumPy or Torch) into `Classifications` without transforming scores.

    `class_ids` defaults to `0..N-1`; `labels` resolves class names.
    """
    from .classifications import Classification, Classifications

    scores = to_numpy(scores)
    class_ids = to_numpy(class_ids)

    if class_ids is not None and len(class_ids) != len(scores):
        raise ValueError(
            f"class_ids describes {len(class_ids)} classes but scores describes {len(scores)}"
        )

    # Resolved once rather than per row: a full score vector is every class the model
    # knows, and scanning the labels for each of them is quadratic.
    names = build_name_index(labels)

    result = Classifications()
    for i, score in enumerate(scores):
        class_id = int(class_ids[i]) if class_ids is not None else i
        result.add_classification(Classification(
            class_id=class_id,
            class_name=names.get(class_id) if names else None,
            confidence=float(score),
        ))

    return result


def from_ultralytics_classification(ultralytics_results: Any,
                                    labels=None,
                                    top_k: Optional[int] = None):
    """Convert a single-image Ultralytics `-cls` `Result` (or 1-element list) into `Classifications`.

    Pass `top_k` to keep only the top `k` ranked classes; raises `ValueError` on multi-image lists or box results.
    """
    from .classifications import Classifications

    if not ultralytics_results:
        return Classifications()

    if isinstance(ultralytics_results, list):
        if len(ultralytics_results) > 1:
            raise ValueError(
                f"{len(ultralytics_results)} images were passed, and only one can be "
                f"converted -- the rest would be silently dropped. Convert each result "
                f"separately: [pf.from_ultralytics_classification(r) for r in results]"
            )
        result = ultralytics_results[0]
    else:
        result = ultralytics_results

    probs = getattr(result, "probs", None)
    if probs is None:
        raise ValueError(
            "this Result carries no class probabilities, so it did not come from a "
            "classification model. Use pf.from_ultralytics() for detection, "
            "segmentation, pose and OBB results."
        )

    # result.names is {int: str}, one of the three label formats already understood.
    names = labels if labels is not None else getattr(result, "names", None)

    classifications = from_scores(probs.data, labels=names)
    return classifications if top_k is None else classifications.top_k(top_k)
