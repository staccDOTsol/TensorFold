"""Local backend registry. Reconcile with the core device-abstraction PR when that interface lands."""

from .errors import BackendUnavailable

# Import paths stay strings so `import tensorfold_backends` does not import mlx, torch, or numpy.
_FACTORIES = {
    "mlx": ("tensorfold_backends.mlx_backend", "MlxBackend"),
    "mps": ("tensorfold_backends.mps_backend", "MpsBackend"),
}


def names():
    """Registered backend names, in a stable order."""
    return tuple(_FACTORIES)


def get(name):
    """Build one backend. Unknown names raise BackendUnavailable."""
    if name not in _FACTORIES:
        raise BackendUnavailable(f"unknown backend {name}; known: {', '.join(names())}")
    module_name, class_name = _FACTORIES[name]
    import importlib
    module = importlib.import_module(module_name)
    return getattr(module, class_name)()


def available():
    """Name to bool. A missing wheel is False, not an exception."""
    return {name: get(name).available() for name in names()}


def prefer_backend(model, *, mlx, mps):
    """mlx, then mps, then cpu. A GGUF file cannot use mlx, so it starts at mps."""
    if not str(model).endswith(".gguf") and mlx:
        return "mlx"
    if mps:
        return "mps"
    return "cpu"


def select_backend(model):
    """The backend object for `prefer_backend`, using what this process can import."""
    choice = prefer_backend(model, mlx=get("mlx").available(), mps=get("mps").available())
    if choice == "cpu":
        return "cpu", get("mps")
    return choice, get(choice)
