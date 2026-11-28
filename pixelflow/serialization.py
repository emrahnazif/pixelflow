import functools
import inspect
from typing import Any, Dict, Tuple

__all__ = ["constructor_fields", "own"]

_CONTAINERS = (list, dict)


@functools.lru_cache(maxsize=None)
def _constructor_arguments(cls: type) -> Tuple[str, ...]:
    return tuple(inspect.signature(cls).parameters)


def constructor_fields(cls: type, data: Dict[str, Any]) -> Dict[str, Any]:
    """Filter `data` to keys accepted by `cls.__init__`, ignoring unknown keys."""
    return {key: data[key] for key in _constructor_arguments(cls) if key in data}


def own(value: Any) -> Any:
    """Recursively copy nested lists and dicts (leaving scalars and non-containers shared)."""
    if isinstance(value, list):
        return [own(item) if isinstance(item, _CONTAINERS) else item for item in value]
    return {key: own(item) if isinstance(item, _CONTAINERS) else item
            for key, item in value.items()}
