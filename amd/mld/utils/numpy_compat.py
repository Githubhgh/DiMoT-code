"""Compatibility shims for third-party packages that still import removed NumPy aliases."""

from __future__ import annotations

import numpy as np


_LEGACY_ALIAS_MAP = {
    "bool": np.bool_,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "unicode": str,
    "str": str,
}


def ensure_numpy_legacy_aliases() -> tuple[str, ...]:
    """Restore NumPy aliases removed in newer releases for legacy deps like chumpy."""
    added = []
    numpy_dict = np.__dict__
    for alias, target in _LEGACY_ALIAS_MAP.items():
        if alias not in numpy_dict:
            setattr(np, alias, target)
            added.append(alias)
    return tuple(added)
