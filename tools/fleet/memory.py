"""Weight budgets for the owner's Strix Halo (gfx1151, 128 GiB unified).

Windows follows ``zig/src/hip/admission.zig`` and ``zig/src/hip/vgm.zig``: the
driver pool is the measured 107.87 GiB (``10787/100`` GiB), free is 107.72 GiB,
and the reserve is a 32nd of the pool (at least 1 GiB). That pool is what HIP
reports on the 96 GiB UMA carve-out; it is not a second subtraction.

Linux follows ``sourceOf``: a HIP total that matches dedicated VRAM is the
firmware carve-out. A larger total is GTT, and the budget is then MemAvailable
minus the unified reserve (a tenth of MemTotal, at least 4 GiB).
"""

from __future__ import annotations

from dataclasses import dataclass

GIB = 1024 ** 3
MIB = 1024 ** 2

WINDOWS_HIP_ADDRESSABLE = (10787 * GIB) // 100
WINDOWS_HIP_FREE = (10772 * GIB) // 100
WINDOWS_CARVEOUT = 4 * GIB
PHYSICAL = 128 * GIB


@dataclass(frozen=True)
class Probe:
    """One machine's memory facts. Missing driver numbers stay None."""

    os: str
    gfx: str | None = None
    physical: int | None = None
    hip_total: int | None = None
    hip_free: int | None = None
    dedicated_vram: int | None = None
    mem_total: int | None = None
    mem_available: int | None = None
    integrated: bool = True
    available_backends: tuple[str, ...] = ("rocm", "cpu")
    carveout: int | None = None


@dataclass(frozen=True)
class Budget:
    known: bool
    room: int = 0
    total: int = 0
    reserve: int = 0
    source: str = ""
    unified: bool = False

    def fits(self, nbytes: int | None) -> bool | None:
        if not self.known or nbytes is None:
            return None
        return nbytes <= self.room


def strix_halo_windows() -> Probe:
    """Owner's box as Windows HIP reports it: 107.87 GiB pool, 107.72 GiB free, 128 GiB physical."""
    return Probe(
        os="windows",
        gfx="gfx1151",
        physical=PHYSICAL,
        hip_total=WINDOWS_HIP_ADDRESSABLE,
        hip_free=WINDOWS_HIP_FREE,
        dedicated_vram=WINDOWS_CARVEOUT,
        carveout=WINDOWS_CARVEOUT,
        integrated=True,
        available_backends=("rocm", "cpu"),
    )


def strix_halo_linux() -> Probe:
    """Same board on Linux, shaped like the gfx1151 receipts: 120 GiB GTT, 512 MiB carve-out."""
    return Probe(
        os="linux",
        gfx="gfx1151",
        physical=PHYSICAL,
        hip_total=120 * GIB,
        hip_free=120 * GIB,
        dedicated_vram=512 * MIB,
        carveout=512 * MIB,
        mem_total=122 * GIB,
        mem_available=110 * GIB,
        integrated=True,
        available_backends=("rocm", "cpu"),
    )


def source_of(probe: Probe) -> str:
    """``card``, ``carve_out`` or ``host``, matching admission.zig's sourceOf."""
    if probe.os == "windows" or not probe.integrated:
        return "card"
    vram = probe.dedicated_vram
    if vram is None or vram <= 0:
        return "host"
    total = probe.hip_total or 0
    if total <= vram and total >= vram - vram // 32:
        return "carve_out"
    return "host"


def _reserve(total: int, unified: bool) -> int:
    if unified:
        return max(4 * GIB, total // 10)
    return max(GIB, total // 32)


def rocm_budget(probe: Probe) -> Budget:
    """Bytes of weights the HIP pool can still take on ``probe``."""
    source = source_of(probe)
    if source == "host":
        if probe.mem_total is None or probe.mem_available is None:
            return Budget(known=False, source="host", unified=True)
        reserve = _reserve(probe.mem_total, True)
        return Budget(
            known=True,
            room=max(0, probe.mem_available - reserve),
            total=probe.mem_total,
            reserve=reserve,
            source="host",
            unified=True,
        )
    total = probe.hip_total
    if not total:
        return Budget(known=False, source=source, unified=False)
    free = probe.hip_free if probe.hip_free is not None else total
    reserve = _reserve(total, False)
    return Budget(
        known=True,
        room=max(0, free - reserve),
        total=total,
        reserve=reserve,
        source=source,
        unified=False,
    )


def host_budget(probe: Probe) -> Budget:
    """CPU (and Apple unified planning) room: physical RAM minus a 4 GiB reserve."""
    total = probe.mem_available or probe.physical or probe.mem_total
    if not total:
        return Budget(known=False, source="host", unified=True)
    reserve = 4 * GIB
    return Budget(known=True, room=max(0, total - reserve), total=total, reserve=reserve, source="host", unified=True)


def budget_for(backend: str, probe: Probe) -> Budget:
    if backend == "rocm":
        return rocm_budget(probe)
    return host_budget(probe)
