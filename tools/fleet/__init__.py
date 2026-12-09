"""Qwencoin fleet classification and backend selection.

The HIP, Metal and CPU registries on main are mirrored in ``adapter``. MPS and an
MLX runtime are not registered there; see ``adapter.RECONCILE``.
"""

from classify import classify
from selection import rank_variants, select, select_base

__all__ = ["classify", "rank_variants", "select", "select_base"]
