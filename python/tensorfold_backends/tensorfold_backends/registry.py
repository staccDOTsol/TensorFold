"""Apple backends registered on the shared ROCm/CPU registry. Order is rocm, mlx, mps, cpu."""

import sys
from pathlib import Path

from .errors import BackendUnavailable


def _load_shared():
    """Import tools.backend.registry from this checkout. An editable install still lives in the repo."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "tools" / "backend" / "registry.py").is_file():
            root = str(parent)
            if root not in sys.path:
                sys.path.insert(0, root)
            break
    from tools.backend.registry import ORDER, Registry, default_registry
    return ORDER, Registry, default_registry


def build_registry():
    """The one registry: ROCm from tools, then MLX, MPS, and the GGUF CPU decoder."""
    _order, _registry, default_registry = _load_shared()
    from .cpu_backend import CpuBackend
    from .mlx_backend import MlxBackend
    from .mps_backend import MpsBackend
    registry = default_registry()
    registry.register(MlxBackend())
    registry.register(MpsBackend())
    registry.register(CpuBackend())
    return registry


def names():
    """Registered names in selection order."""
    order, _registry, _default = _load_shared()
    return order


def get(name):
    """One backend. `cpu` is the GGUF decoder, not an alias of MPS."""
    try:
        return build_registry().get(name)
    except KeyError as exc:
        raise BackendUnavailable(f"unknown backend {name}; known: {', '.join(names())}") from exc


def available():
    """Name to bool. A missing wheel is False, not an exception."""
    registry = build_registry()
    return {name: registry.get(name).available() for name in names() if name in registry._backends}


def prefer_backend(model, *, rocm=False, mlx=False, mps=False):
    """First available of rocm, mlx, mps, cpu. GGUF skips mlx; an MLX repo skips mps and cpu."""
    gguf = str(model).endswith(".gguf")
    for name, ok in (("rocm", rocm), ("mlx", mlx), ("mps", mps), ("cpu", True)):
        if not ok:
            continue
        if name == "mlx" and gguf:
            continue
        if name in ("mps", "cpu") and not gguf:
            continue
        return name
    return None


def select_backend(model):
    """Walk the shared order and return a backend that can generate this model."""
    registry = build_registry()
    gguf = str(model).endswith(".gguf")
    for name in names():
        backend = registry._backends.get(name)
        if backend is None or not backend.available():
            continue
        if not hasattr(backend, "generate"):
            continue
        formats = backend.formats() if hasattr(backend, "formats") else ()
        gguf_ok = any(str(fmt).startswith("gguf") for fmt in formats)
        if gguf and not gguf_ok:
            continue
        if not gguf and "mlx-affine" not in formats:
            continue
        return name, backend
    raise BackendUnavailable(f"no available backend can generate {model}")
