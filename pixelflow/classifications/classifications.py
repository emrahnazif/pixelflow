import copy as copy_module
import json

from pixelflow.serialization import constructor_fields, own
from pixelflow.validators import round_to_decimal
from typing import Any, Dict, Iterator, List, Optional, Union

__all__ = ["Classification", "Classifications"]


class Classification:
    """One candidate image-level class prediction (`class_id`, optional `class_name`, raw `confidence`).

    `confidence` is kept on the model's own scale (probability, logit, or similarity) and rounded to `CONFIDENCE_DECIMALS`.
    """

    def __init__(self,
                 class_id: Optional[int] = None,
                 class_name: Optional[str] = None,
                 confidence: Optional[float] = None,
                 metadata: Optional[Dict[str, Any]] = None):
        # Coercing here rather than at serialization keeps numpy scalars - which every
        # framework hands over - from reaching to_dict() and breaking json.dumps().
        self.class_id = int(class_id) if class_id is not None else None
        self.class_name = str(class_name) if class_name is not None else None
        self.confidence = round_to_decimal(confidence)
        self.metadata = metadata

    def copy(self) -> "Classification":
        """Return an independent copy with deep-copied `metadata`."""
        # The values were coerced and rounded on the way in, so re-running __init__ on
        # them is a guaranteed no-op. top_k and filter_by_confidence clone every retained
        # row, which made that no-op measurable on full 1000-class results. Same reasoning
        # as KeyPoint._clone.
        twin = object.__new__(Classification)
        twin.__dict__.update(self.__dict__)
        if self.metadata is not None:
            twin.metadata = copy_module.deepcopy(self.metadata)
        return twin

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-safe dict (`metadata` is referenced directly; treat as read-only)."""
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Classification":
        """Rebuild an independent `Classification` from a `to_dict()` dict, ignoring unknown keys."""
        return cls(**own(constructor_fields(cls, data)))

    def __repr__(self) -> str:
        return (f"Classification(class_id={self.class_id!r}, "
                f"class_name={self.class_name!r}, confidence={self.confidence!r})")


class Classifications:
    """Collection of competing `Classification` candidates for one image.

    Supports indexing/slicing, ranking (`top1`, `top_k`), thresholding (`filter_by_confidence`), and JSON round-trip.
    """

    def __init__(self,
                 classifications: Optional[List[Classification]] = None,
                 inference_id: Optional[str] = None,
                 metadata: Optional[Dict[str, Any]] = None):
        self.classifications: List[Classification] = list(classifications) if classifications else []
        self.inference_id = inference_id
        self.metadata = metadata

    def add_classification(self, classification: Classification) -> None:
        """Append a `Classification` candidate to the collection."""
        self.classifications.append(classification)

    def __len__(self) -> int:
        return len(self.classifications)

    def __iter__(self) -> Iterator[Classification]:
        return iter(self.classifications)

    def __getitem__(self, index) -> Union[Classification, "Classifications"]:
        if isinstance(index, slice):
            return self._rebuild(self.classifications[index])
        return self.classifications[index]

    def _rebuild(self, rows: List[Classification]) -> "Classifications":
        return Classifications(
            rows,
            inference_id=self.inference_id,
            metadata=copy_module.deepcopy(self.metadata) if self.metadata is not None else None,
        )

    @property
    def top1(self) -> Optional[Classification]:
        """Highest-scoring `Classification`, or `None` if empty or all rows are unscored."""
        scored = [c for c in self.classifications if c.confidence is not None]
        if not scored:
            return None
        return max(scored, key=lambda c: c.confidence)

    def top_k(self, n: int) -> "Classifications":
        """Return a new `Classifications` with the `n` highest-scoring rows (unscored rows sort last)."""
        # Unscored rows sort to the bottom rather than raising on the comparison.
        ranked = sorted(
            self.classifications,
            key=lambda c: c.confidence if c.confidence is not None else float("-inf"),
            reverse=True,
        )
        return self._rebuild([c.copy() for c in ranked[:n]])

    def filter_by_confidence(self, threshold: float) -> "Classifications":
        """Return a new `Classifications` keeping rows with `confidence >= threshold` in input order."""
        kept = [c.copy() for c in self.classifications
                if c.confidence is not None and c.confidence >= threshold]
        return self._rebuild(kept)

    def copy(self) -> "Classifications":
        """Return an independent deep copy of the collection."""
        return self._rebuild([c.copy() for c in self.classifications])

    def to_dict(self) -> List[Dict[str, Any]]:
        """Convert all classification rows to a list of `Classification.to_dict()` dicts."""
        return [c.to_dict() for c in self.classifications]

    def to_json(self, indent: Optional[int] = 4) -> str:
        """Serialize all classifications to a JSON string. Pass `indent=None` for compact output."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, items: List[Dict[str, Any]]) -> "Classifications":
        """Rebuild a `Classifications` collection from a list of `to_dict()` dicts (rows only)."""
        return cls([Classification.from_dict(item) for item in items])

    @classmethod
    def from_json(cls, text: Union[str, bytes]) -> "Classifications":
        """Rebuild a `Classifications` collection from a `to_json()` string or bytes."""
        return cls.from_dict(json.loads(text))

    def __repr__(self) -> str:
        return f"Classifications({len(self.classifications)} rows)"
