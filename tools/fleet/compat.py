"""Per-backend status for one classified profile on one memory probe."""

from __future__ import annotations

from dataclasses import dataclass

import adapter
from classify import Profile
from memory import Budget, Probe, budget_for, strix_halo_linux

STATUSES = (
    "native",
    "dequant fallback",
    "needs new kernel",
    "too big",
    "not targeted: full precision",
    "n/a",
)


@dataclass(frozen=True)
class Assessment:
    status: str
    kernel: str
    note: str
    registered: bool = True


def assess(profile: Profile, backend: str, probe: Probe, linux: Probe | None = None) -> Assessment:
    """Status of ``profile`` on ``backend``. ROCm fit uses ``probe``; Linux GTT is only a note."""
    if profile.kind != "model":
        return Assessment("n/a", "skipped", "")
    if profile.full_precision:
        return Assessment("not targeted: full precision", "skipped", _full_note(profile))
    native = adapter.is_native(backend, profile.engine, profile.format)
    unwired = adapter.is_unwired(backend, profile.engine, profile.format)
    dequant = adapter.can_dequant(backend, profile.engine, profile.format)
    budget = budget_for(backend, probe)
    notes: list[str] = []
    if unwired:
        notes.append(adapter.UNWIRED_NOTE)
        native = True
    resident = profile.weight_bytes
    if native:
        return _sized("native", "native", resident, budget, probe, backend, linux, notes, registered=not unwired)
    if dequant:
        expanded = (profile.param_count or 0) * 2 or None
        notes.append("GGUF is not a serve format; dequant would enter the family's bf16 kernels")
        return _sized("dequant fallback", "dequant", expanded or resident, budget, probe, backend, linux, notes)
    if budget.known and resident is not None and resident > budget.room:
        notes.append("packed file exceeds this budget, and no kernel is registered")
        if backend == "rocm":
            notes.append(_linux_clause(resident, linux or strix_halo_linux()))
        return Assessment("too big", "missing", _join(notes), registered=False)
    return Assessment("needs new kernel", "missing", _join(notes), registered=False)


def _sized(status, kernel, nbytes, budget: Budget, probe: Probe, backend, linux, notes, registered=True):
    if budget.known and nbytes is not None and nbytes > budget.room:
        if backend == "rocm":
            notes.append(_linux_clause(nbytes, linux or strix_halo_linux()))
        return Assessment("too big", kernel, _join(notes), registered=registered)
    return Assessment(status, kernel, _join(notes), registered=registered)


def _linux_clause(nbytes: int, linux: Probe) -> str:
    other = budget_for("rocm", linux)
    if other.known and other.fits(nbytes):
        return "within the Linux GTT budget on this board"
    if other.known:
        return "also past the Linux GTT budget on this board"
    return ""


def _full_note(profile: Profile) -> str:
    if profile.weight_bytes:
        gib = profile.weight_bytes / (1024 ** 3)
        return f"full-precision weights ({gib:.1f} GiB on disk) are out of scope"
    return "full-precision weights are out of scope"


def _join(notes: list[str]) -> str:
    return " ".join(note for note in notes if note).strip()
