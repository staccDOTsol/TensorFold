"""Qwencoin fleet classification and backend selection.

The HIP, Metal and CPU registries on main are mirrored in ``adapter``. MPS and an
MLX runtime are not registered there; see ``adapter.RECONCILE``.
"""

import sys
from pathlib import Path

# Discovery from the repo root loads this package, whose modules import each other by name.
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from .classify import classify
from .selection import rank_variants, select, select_base

__all__ = ["classify", "rank_variants", "select", "select_base"]
