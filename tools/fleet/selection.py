"""Pick a backend for one repo, and rank abliterated quants ahead of other variants."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from classify import Profile, classify
from compat import Assessment, assess
from memory import Probe, strix_halo_windows

ORDER = ("rocm", "mlx", "mps", "cpu")
RUNNABLE = frozenset({"native", "dequant fallback"})


@dataclass
class Decision:
    repo: str
    backend: str | None
    status: str
    family: str
    format: str
    engine: str | None
    reason: str
    registered: bool = True
    assessments: dict[str, str] = field(default_factory=dict)
    considered: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "repo": self.repo,
            "backend": self.backend,
            "status": self.status,
            "family": self.family,
            "format": self.format,
            "engine": self.engine,
            "reason": self.reason,
            "registered": self.registered,
            "assessments": self.assessments,
            "considered": self.considered,
        }


def rank_variants(profiles: list[Profile]) -> list[Profile]:
    """Abliterated quants, then other quants, then full-precision repos."""

    def tier(profile: Profile) -> tuple[int, str]:
        if profile.abliterated and profile.quantized:
            group = 0
        elif profile.quantized:
            group = 1
        elif profile.full_precision:
            group = 2
        else:
            group = 3
        return (group, profile.repo)

    return sorted(profiles, key=tier)


def select(
    target: str,
    machine: Probe | None = None,
    catalog: dict[str, Profile] | None = None,
    source: dict | None = None,
) -> Decision:
    """Select a backend for a repo id, a local path, or an already fetched ``source``."""
    probe = machine or strix_halo_windows()
    profile = _profile(target, catalog, source)
    return decide(profile, probe)


def select_base(profiles: list[Profile], machine: Probe | None = None) -> Decision:
    """The first runnable repo in ``rank_variants`` order, else the top profile's refusal."""
    probe = machine or strix_halo_windows()
    ordered = rank_variants(profiles)
    if not ordered:
        return Decision("", None, "n/a", "", "unknown", None, "no variants")
    skipped: list[str] = []
    for profile in ordered:
        decision = decide(profile, probe)
        if decision.backend:
            decision.considered = skipped
            return decision
        skipped.append(profile.repo)
    decision = decide(ordered[0], probe)
    decision.considered = skipped
    return decision


def decide(profile: Profile, probe: Probe) -> Decision:
    assessments = {backend: assess(profile, backend, probe) for backend in ORDER}
    view = {backend: item.status for backend, item in assessments.items()}
    if profile.full_precision or profile.kind != "model":
        status = "n/a" if profile.kind != "model" else "not targeted: full precision"
        return Decision(
            profile.repo, None, status, profile.family, profile.format, profile.engine,
            _reason(profile, None, assessments.get("rocm")), True, view,
        )
    for kernel in ("native", "dequant"):
        for backend in ORDER:
            if backend not in probe.available_backends:
                continue
            item = assessments[backend]
            if item.kernel == kernel and item.status in RUNNABLE:
                return Decision(
                    profile.repo, backend, item.status, profile.family, profile.format, profile.engine,
                    _reason(profile, backend, item), item.registered, view,
                )
    lead = "rocm" if "rocm" in probe.available_backends else next(iter(probe.available_backends), "rocm")
    item = assessments.get(lead) or Assessment("needs new kernel", "missing", "")
    return Decision(
        profile.repo, None, item.status, profile.family, profile.format, profile.engine,
        _reason(profile, None, item), item.registered, view,
    )


def _reason(profile: Profile, backend: str | None, item: Assessment | None) -> str:
    if profile.kind != "model":
        return "not a model checkpoint"
    if profile.full_precision:
        return "not targeted: full precision"
    if backend is None:
        return (item.note if item and item.note else item.status if item else "no backend")
    bits = [f"{backend} {item.status if item else ''}".strip()]
    if item and not item.registered:
        bits.append("not in the HIP host registry")
    if item and item.note:
        bits.append(item.note)
    if backend == "mlx":
        bits.append("MLX runtime is not registered on main; match is the Metal mlx-* contract")
    return "; ".join(bits)


def _profile(target: str, catalog: dict[str, Profile] | None, source: dict | None) -> Profile:
    if source is not None:
        return classify(source)
    if catalog and target in catalog:
        return catalog[target]
    path = Path(target)
    if path.exists():
        from local import read_local
        return classify(read_local(path))
    return Profile(repo=target, format="unknown", family="unknown")
