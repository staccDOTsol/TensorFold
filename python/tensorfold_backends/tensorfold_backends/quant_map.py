"""Parse MLX affine and lecore per-module quantization maps. No mlx import."""

from .errors import FullPrecisionRefused, UnsupportedDtype

_REFUSED_MODE_TOKENS = ("fp8", "float8", "mxfp", "nvfp")


class ModuleQuant:
    """One module's affine bits, group size, and mode."""

    def __init__(self, bits, group_size, mode):
        self.bits = bits
        self.group_size = group_size
        self.mode = mode


class QuantMap:
    """Default affine quant plus any per-module lecore overrides."""

    def __init__(self, bits, group_size, mode, modules):
        self.bits = bits
        self.group_size = group_size
        self.mode = mode
        self.modules = modules
        hist = {}
        for item in modules.values():
            hist[item.bits] = hist.get(item.bits, 0) + 1
        self.histogram = dict(sorted(hist.items()))
        self.lecore = bool(modules)

    def embed_bits(self):
        """Embedding override, or the default when the map does not name one."""
        item = self.modules.get("model.embed_tokens")
        return self.bits if item is None else item.bits

    def lm_head_bits(self):
        """Output-head override, or None when the head is tied and absent from the map."""
        item = self.modules.get("lm_head")
        return None if item is None else item.bits


def _refuse_mode(mode, where):
    if any(token in mode for token in _REFUSED_MODE_TOKENS):
        raise UnsupportedDtype(f"{where}: {mode} is not supported on MPS and is not an MLX affine lecore quant")
    if mode != "affine":
        raise UnsupportedDtype(f"{where}: mode {mode} is not affine; this backend loads MLX affine and lecore only")


def _as_module(value, default_bits, default_group, default_mode, key):
    bits = value.get("bits", default_bits)
    group = value.get("group_size", default_group)
    mode = str(value.get("mode", default_mode)).lower()
    _refuse_mode(mode, key)
    if not isinstance(bits, int) or not isinstance(group, int):
        raise UnsupportedDtype(f"{key}: bits and group_size must be integers")
    if bits >= 16:
        raise FullPrecisionRefused(f"{key}: {bits}-bit weights are full precision on this backend")
    if bits < 2 or group < 1:
        raise UnsupportedDtype(f"{key}: bits {bits} group_size {group} is not a supported affine quant")
    return ModuleQuant(bits, group, mode)


def quantization_block(config):
    """The MLX `quantization` map, or a legacy copy stored only under `quantization_config`."""
    primary = config.get("quantization")
    if isinstance(primary, dict) and "bits" in primary:
        return primary
    legacy = config.get("quantization_config")
    if isinstance(legacy, dict):
        method = legacy.get("quant_method")
        if method:
            raise UnsupportedDtype(f"quant_method {method} is not MLX affine or lecore")
        if "bits" in legacy:
            return legacy
    raise FullPrecisionRefused("checkpoint has no quantization block; full-precision weights are refused")


def parse_quantization(config):
    """Build a QuantMap or raise if the checkpoint is full precision, FP8, or not affine."""
    block = quantization_block(config)
    mode = str(block.get("mode", "affine")).lower()
    _refuse_mode(mode, "quantization")
    bits = block.get("bits")
    group = block.get("group_size")
    if not isinstance(bits, int) or not isinstance(group, int):
        raise FullPrecisionRefused("quantization block has no integer bits and group_size")
    if bits >= 16:
        raise FullPrecisionRefused(f"{bits}-bit weights are full precision on this backend")
    if bits < 2 or group < 1:
        raise UnsupportedDtype(f"bits {bits} group_size {group} is not a supported affine quant")
    modules = {}
    for key, value in block.items():
        if isinstance(value, dict):
            modules[key] = _as_module(value, bits, group, mode, key)
    return QuantMap(bits, group, mode, modules)


def ssd_ple_block(config):
    """The Qwen4 SSD-PLE manifest pointer, or None when this repo keeps PLE in the weights."""
    block = config.get("ssd_ple")
    if not block:
        return None
    if not isinstance(block, dict):
        raise UnsupportedDtype("ssd_ple must be an object")
    fmt = block.get("format")
    if fmt != "int8_per_row_f16":
        raise UnsupportedDtype(f"SSD-PLE format {fmt} is not int8_per_row_f16")
    if "path" not in block:
        raise UnsupportedDtype("ssd_ple.path is missing")
    return block


def choose_loader(config):
    """`ssd_ple` for the Qwen4 n-gram table on disk, otherwise stock `mlx_lm`."""
    parse_quantization(config)
    if ssd_ple_block(config) is not None:
        return "ssd_ple"
    return "mlx_lm"
