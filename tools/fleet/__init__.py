"""Qwencoin fleet classification and backend selection.

The HIP, Metal and CPU registries on main are mirrored in ``adapter``. MPS and an
MLX runtime are not registered there; see ``adapter.RECONCILE``.
Scripts under this directory import each other by module name, so this package
puts its own directory on the path before those imports.
"""

import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from .classify import classify
from .selection import rank_variants, select, select_base

__all__ = ["classify", "rank_variants", "select", "select_base"]
