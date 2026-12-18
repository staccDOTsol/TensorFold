"""Backend formats the fleet selector can see on this tree.

Wired tables follow the host registries. ``rocm`` is ``zig/src/native/hip.zig``
(qwen3_5 formats from ``formatsOf``, flashnext and nemotron from their HIP
natives, qwen3 bf16 from ``families/qwen3/native.zig``). ``mlx`` is the ``mlx-*``
subset of ``zig/src/native/metal_families.zig``, plus DeepSeek-V4.1's Metal
entry (``families/deepseek_v41/metal/entry.zig``). ``cpu`` is
``zig/src/native/cpu.zig``. Inkling's HIP loader admits formats the HIP host
registers ``inkling2_loop`` for ``modelopt-nvfp4`` (``families/inkling2/hip_open.zig``).

RECONCILE: no open pull request on this repository exposes an MPS runtime or an
MLX runtime. ``mps`` is empty on purpose. The MLX column is the Metal weight
contract an MLX backend should adopt, not a second engine. When the device
registry lands, replace ``ROCM`` / ``METAL`` / ``CPU`` with that registry
instead of growing these tables.
"""

from __future__ import annotations

RECONCILE = (
    "MPS and MLX runtimes are not on main (no open registry PR as of this "
    "branch). rocm/cpu/metal tables mirror zig/src/native/{hip.zig,cpu.zig,"
    "metal_families.zig}. Inkling HIP registers modelopt-nvfp4; other Inkling formats stay unwired."
)


def _mlx(bits: tuple[int, ...] = (2, 3, 4, 5, 6, 8), groups: tuple[int, ...] = (32, 64, 128)) -> tuple[str, ...]:
    return tuple(f"mlx-q{b}g{g}" for b in bits for g in groups)


_MLX = _mlx()
_MLX_G64 = _mlx(groups=(64,))

# Chat formats the HIP host registers. qwen3_5 bf16 is decision-only, so it is absent.
ROCM: dict[str, tuple[str, ...]] = {
    "qwen3_5": _MLX + ("modelopt-nvfp4", "modelopt-fp8"),
    "qwen3_5_moe": _MLX,
    "qwen4_exp": ("mlx-q3g32", "mlx-q4g32", "mlx-q4g64", "mlx-q6g32", "mlx-q8g64", "tfq6", "modelopt-mixed"),
    "nemotron_h": ("mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64"),
    "qwen3": ("bf16",),
    "inkling2_loop": ("modelopt-nvfp4",),
}

# A loader exists for these formats; native/hip.zig does not serve them.
ROCM_UNWIRED: dict[str, tuple[str, ...]] = {
    "inkling2_loop": ("mxfp8", "mlx-q4g64", "exl3"),
    "inkling2": ("exl3",),
}

_QWEN4 = (
    "exlr8", "bf16", "mlx-q4g32", "mlx-q4g64", "mlx-q4g128",
    "mlx-q8g32", "mlx-q8g64", "mlx-q8g128", "modelopt-fp8", "modelopt-nvfp4",
)
METAL: dict[str, tuple[str, ...]] = {
    "qwen4": _QWEN4,
    "qwen4_moe": _QWEN4,
    "qwen3_5": _MLX + ("exl3",),
    "qwen3_5_moe": _MLX,
    "qwen4_exp": _MLX + ("tfq3", "exlr8", "bf16", "exl3"),
    "nemotron_h": _MLX,
    "glm5_next": ("mlx-q4g64", "tfq3"),
    "gemma4": _MLX_G64 + ("exlr8",),
    "llama": ("bf16", "compressed-tensors-int4-g32", "tfq5", "mlx-q4g32", "mlx-q4g64", "mlx-q8g32", "mlx-q8g64"),
    "mistral": ("bf16", "compressed-tensors-int4-g32", "mlx-q4g32", "mlx-q4g64", "mlx-q8g32", "mlx-q8g64"),
    "qwen2": ("tfq5",),
    "qwen3": ("bf16",),
    "flint": ("mlx-q4g64",),
    "inkling2_loop": ("modelopt-nvfp4", "tfq3", "tfq5", "mlx-q4g64"),
    "inkling2": ("exl3",),
    "deepseek_v41": ("fp8", "exl3"),
}

CPU: dict[str, tuple[str, ...]] = {
    "qwen3_5": ("mlx-q4g64",),
}

# Families whose wired path is bf16 chat, so a GGUF integer quant can expand into it.
DEQUANT_BF16: dict[str, frozenset[str]] = {
    "rocm": frozenset({"qwen3"}),
}

UNWIRED_NOTE = (
    "HIP loader admits this format; zig/src/native/hip.zig does not register the family yet"
)


def formats_for(backend: str, engine: str | None) -> tuple[str, ...]:
    """Formats ``backend`` advertises for ``engine`` (empty when the engine is absent)."""
    if not engine:
        return ()
    if backend == "rocm":
        return ROCM.get(engine, ())
    if backend == "cpu":
        return CPU.get(engine, ())
    if backend == "mlx":
        return tuple(fmt for fmt in METAL.get(engine, ()) if fmt.startswith("mlx-"))
    return ()


def is_native(backend: str, engine: str | None, fmt: str) -> bool:
    return bool(fmt) and fmt in formats_for(backend, engine)


def is_unwired(backend: str, engine: str | None, fmt: str) -> bool:
    return backend == "rocm" and bool(engine) and fmt in ROCM_UNWIRED.get(engine, ()) and fmt not in ROCM.get(engine, ())


def can_dequant(backend: str, engine: str | None, fmt: str) -> bool:
    """True when ``fmt`` is a GGUF integer quant and this backend already runs the family in bf16."""
    if not engine or engine not in DEQUANT_BF16.get(backend, frozenset()):
        return False
    if not fmt.startswith("gguf-"):
        return False
    tail = fmt[5:]
    return not tail.startswith(("bf16", "f16", "f32"))
