"""Unified-memory fit. The budget is the machine's RAM unless a caller passes one."""

import sys
from pathlib import Path

from .errors import MemoryFitError

# The M3 Pro the owner named. Apple reports this class as 36 GB.
M3_PRO_BYTES = 36 * 1024 ** 3
# macOS plus ordinary apps. The model cards still tell you to raise the Metal wired limit.
DEFAULT_RESERVE_BYTES = 8 * 1024 ** 3
WIRED_LIMIT_MB = 30000
DEFAULT_CONTEXT = 8192


def parse_sysctl_memsize(text):
    """Bytes from `sysctl -n hw.memsize`."""
    return int(str(text).strip())


def parse_meminfo(text):
    """Bytes from a /proc/meminfo MemTotal line. The kernel reports that field in KiB."""
    for line in str(text).splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024
    raise ValueError("MemTotal is missing")


def machine_memory_bytes():
    """Installed RAM. macOS uses sysctl hw.memsize; Linux uses MemTotal."""
    if sys.platform == "darwin":
        import subprocess
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        return parse_sysctl_memsize(out)
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        return parse_meminfo(meminfo.read_text(encoding="utf-8"))
    raise MemoryFitError("could not read installed RAM from sysctl hw.memsize or /proc/meminfo")


class Fit:
    """Resident bytes against a budget. `level` is ok, tight, raise_wired, or refuse."""

    def __init__(self, level, budget, reserve, resident, messages, kv=0, file_bytes=0):
        self.level = level
        self.budget = budget
        self.reserve = reserve
        self.resident = resident
        self.kv = kv
        self.file_bytes = file_bytes
        self.messages = list(messages)

    @property
    def ok(self):
        """False only when the resident set is larger than the whole budget."""
        return self.level != "refuse"


def kv_bytes(layers, kv_heads, head_dim, seq, bytes_per=2):
    """FP16 K and V for `layers` of grouped attention. Linear-attention state is not included."""
    if min(layers, kv_heads, head_dim, seq, bytes_per) < 0:
        raise ValueError("KV shape must be non-negative")
    return 2 * layers * kv_heads * head_dim * seq * bytes_per


def qwen3_counts(hidden, layers, intermediate, vocab, heads, kv_heads, head_dim, tied):
    """Parameter count of a bias-free Qwen3-style dense model, from its config dims."""
    q_out = heads * head_dim
    kv_out = kv_heads * head_dim
    per_layer = q_out * hidden + 2 * kv_out * hidden + q_out * hidden + 3 * intermediate * hidden
    norms = layers * (2 * hidden + 2 * head_dim) + hidden
    head = 0 if tied else vocab * hidden
    return vocab * hidden + layers * per_layer + head + norms


def qwen3_resident(hidden, layers, intermediate, vocab, heads, kv_heads, head_dim, tied, seq):
    """Bytes that stay hot if each layer is dequantized to FP16 only while it runs."""
    embed = vocab * hidden * 2
    head = 0 if tied else embed
    q_out = heads * head_dim
    kv_out = kv_heads * head_dim
    layer = (q_out * hidden + 2 * kv_out * hidden + q_out * hidden + 3 * intermediate * hidden) * 2
    kv = kv_bytes(layers, kv_heads, head_dim, seq)
    return embed + head + layer + kv, kv


def assess(resident, *, budget=M3_PRO_BYTES, reserve=DEFAULT_RESERVE_BYTES, kv=0, file_bytes=0, label="model"):
    """Classify `resident` bytes. The GGUF file size is a warning, not part of the hot set."""
    messages = []
    usable = budget - reserve
    if resident > budget:
        level = "refuse"
        messages.append(
            f"{label}: {resident} resident bytes exceed the {budget}-byte budget "
            f"({kv} of that is FP16 KV)"
        )
    elif resident > usable:
        level = "raise_wired"
        messages.append(
            f"{label}: {resident} resident bytes fit {budget} only if the {reserve}-byte reserve is given up"
        )
    elif resident > int(usable * 0.85):
        level = "tight"
        messages.append(f"{label}: {resident} resident bytes leave little room inside the {usable}-byte usable budget")
    else:
        level = "ok"
        messages.append(f"{label}: {resident} resident bytes fit a {budget}-byte budget with {reserve} held back")
    if file_bytes and file_bytes + resident > usable:
        messages.append(
            f"{label}: do not keep the {file_bytes}-byte GGUF hot in the page cache; this loader reads each tensor"
        )
    if budget == M3_PRO_BYTES and (level != "ok" or resident >= 12 * 10 ** 9):
        messages.append(
            "On a 36 GB Mac, raise the Metal wired limit if the load is killed: "
            f"sudo sysctl iogpu.wired_limit_mb={WIRED_LIMIT_MB}"
        )
    return Fit(level, budget, reserve, resident, messages, kv=kv, file_bytes=file_bytes)


def require_fit(fit):
    """Raise MemoryFitError when assess refused the resident set."""
    if not fit.ok:
        raise MemoryFitError("; ".join(fit.messages))
    return fit
