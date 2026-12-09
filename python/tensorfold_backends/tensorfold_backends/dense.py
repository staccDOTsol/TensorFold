"""NumPy Qwen3 decode and the pure fallbacks used when a CUDA or HIP kernel is not present."""

import numpy as np

from .errors import UnsupportedDtype


class QwenShape:
    """Dims of a bias-free Qwen3 (or Llama) GGUF, taken from tensor shapes and metadata."""

    def __init__(self, layers, hidden, intermediate, heads, kv_heads, head_dim, vocab, eps, rope_theta, tied, qk_norm):
        self.layers = layers
        self.hidden = hidden
        self.intermediate = intermediate
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.vocab = vocab
        self.eps = eps
        self.rope_theta = rope_theta
        self.tied = tied
        self.qk_norm = qk_norm


def rms_norm(x, weight, eps):
    """RMSNorm over the last axis. `weight` broadcasts across leading axes."""
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(weight, dtype=np.float32)
    var = np.mean(np.square(xf), axis=-1, keepdims=True)
    return xf * np.reciprocal(np.sqrt(var + np.float32(eps))) * wf


def rope(q, k, positions, theta):
    """Rotate-half RoPE. Position 0 is the identity."""
    dim = q.shape[-1]
    freq = np.float32(1) / (np.float32(theta) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)))
    ang = positions.astype(np.float32)[:, None] * freq[None, :]
    cos = np.cos(ang).astype(np.float32)
    sin = np.sin(ang).astype(np.float32)
    return _rotate(q, cos, sin), _rotate(k, cos, sin)


def _rotate(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    # cos/sin are (seq, half); broadcast over heads.
    cos = cos[:, None, :]
    sin = sin[:, None, :]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return np.concatenate([out1, out2], axis=-1).astype(np.float32)


def swiglu(x, gate_w, up_w, down_w):
    """SwiGLU MLP. Weights are (out, in), matching llama.cpp GGUF layout."""
    xf = np.asarray(x, dtype=np.float32)
    gate = xf @ np.asarray(gate_w, dtype=np.float32).T
    up = xf @ np.asarray(up_w, dtype=np.float32).T
    hidden = (gate * _sigmoid(gate)) * up
    return hidden @ np.asarray(down_w, dtype=np.float32).T


def _sigmoid(x):
    return np.reciprocal(np.float32(1) + np.exp(-x))


def gqa(q, k, v):
    """Causal grouped-query attention. q is the new rows; k and v may already hold the cache."""
    new, heads, dim = q.shape
    total = k.shape[0]
    if total < new:
        raise UnsupportedDtype(f"KV length {total} is shorter than the query length {new}")
    kv_heads = k.shape[1]
    if heads % kv_heads:
        raise UnsupportedDtype(f"head count {heads} is not a multiple of kv heads {kv_heads}")
    rep = heads // kv_heads
    k = np.repeat(k, rep, axis=1)
    v = np.repeat(v, rep, axis=1)
    scale = np.float32(1) / np.sqrt(np.float32(dim))
    scores = np.matmul(q.transpose(1, 0, 2), k.transpose(1, 2, 0)) * scale
    past = total - new
    rows = past + np.arange(new)
    blocked = np.arange(total)[None, :] > rows[:, None]
    scores = scores + np.where(blocked, np.float32(-1e30), np.float32(0))
    scores = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights = weights / weights.sum(axis=-1, keepdims=True)
    out = np.matmul(weights, v.transpose(1, 0, 2))
    return out.transpose(1, 0, 2).astype(np.float32)


def moe(x, gate_w, expert_w1, expert_w2, top_k):
    """Softmax top-k mixture. expert_w1 is (experts, hidden, in) and expert_w2 is (experts, out, hidden)."""
    xf = np.asarray(x, dtype=np.float32)
    logits = xf @ np.asarray(gate_w, dtype=np.float32).T
    if top_k < 1 or top_k > logits.shape[-1]:
        raise UnsupportedDtype(f"top_k {top_k} is outside 1..{logits.shape[-1]}")
    index = np.argpartition(-logits, top_k - 1, axis=-1)[..., :top_k]
    picked = np.take_along_axis(logits, index, axis=-1)
    picked = picked - picked.max(axis=-1, keepdims=True)
    weight = np.exp(picked)
    weight = weight / weight.sum(axis=-1, keepdims=True)
    w1 = np.asarray(expert_w1, dtype=np.float32)
    w2 = np.asarray(expert_w2, dtype=np.float32)
    out = np.zeros((xf.shape[0], w2.shape[1]), dtype=np.float32)
    for row in range(xf.shape[0]):
        for slot in range(top_k):
            expert = int(index[row, slot])
            hidden = xf[row] @ w1[expert].T
            hidden = hidden * _sigmoid(hidden)
            out[row] += weight[row, slot] * (hidden @ w2[expert].T)
    return out


def matmul(a, b):
    """Plain matmul used in place of a CUDA or HIP WMMA kernel."""
    return np.asarray(a, dtype=np.float32) @ np.asarray(b, dtype=np.float32)


def run(name, *args, **kwargs):
    """Dispatch a pure fallback by name."""
    key = name.lower()
    if key == "rms_norm":
        return rms_norm(*args, **kwargs)
    if key == "rope":
        return rope(*args, **kwargs)
    if key == "swiglu":
        return swiglu(*args, **kwargs)
    if key == "gqa":
        return gqa(*args, **kwargs)
    if key == "moe":
        return moe(*args, **kwargs)
    if key == "matmul":
        return matmul(*args, **kwargs)
    raise UnsupportedDtype(f"{name} has no pure fallback")


def shape_from_tensors(names, metadata):
    """Build a QwenShape from llama.cpp tensor names. Refuses architectures this path does not decode."""
    arch = metadata.get("general.architecture", "qwen3")
    if arch not in ("qwen3", "llama"):
        raise UnsupportedDtype(
            f"GGUF architecture {arch} is not decoded on MPS; use the MLX backend for lecore MLX repos"
        )
    if "blk.0.attn_q.bias" in names:
        raise UnsupportedDtype("attn_q.bias is present; this MPS path loads bias-free qwen3 GGUF only")
    layers = 0
    while f"blk.{layers}.attn_q.weight" in names:
        layers += 1
    if layers == 0 or "token_embd.weight" not in names:
        raise UnsupportedDtype("GGUF is missing token_embd.weight or blk.0.attn_q.weight")
    needed = ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight")
    for suffix in needed:
        if f"blk.0.{suffix}" not in names:
            raise UnsupportedDtype(f"GGUF is missing blk.0.{suffix}")
    if "output_norm.weight" not in names:
        raise UnsupportedDtype("GGUF is missing output_norm.weight")
    heads = int(metadata.get(f"{arch}.attention.head_count", 0) or 0)
    kv_heads = int(metadata.get(f"{arch}.attention.head_count_kv", 0) or 0)
    head_dim = int(metadata.get(f"{arch}.attention.key_length", 0) or 0)
    if not heads or not kv_heads or not head_dim:
        raise UnsupportedDtype(f"GGUF metadata for {arch} is missing head_count, head_count_kv, or key_length")
    eps = float(metadata.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))
    theta = float(metadata.get(f"{arch}.rope.freq_base", 1000000))
    tied = "output.weight" not in names
    qk_norm = "blk.0.attn_q_norm.weight" in names
    return QwenShape(layers, 0, 0, heads, kv_heads, head_dim, 0, eps, theta, tied, qk_norm)


class KVCache:
    """K and V already consumed. `pos` is the next absolute RoPE position."""

    def __init__(self, shape):
        self.k = [np.zeros((0, shape.kv_heads, shape.head_dim), np.float32) for _ in range(shape.layers)]
        self.v = [np.zeros((0, shape.kv_heads, shape.head_dim), np.float32) for _ in range(shape.layers)]
        self.pos = 0


def step(get, shape, tokens, cache):
    """Logits for the new tokens. Appends their K and V and does not recompute the prefix."""
    tokens = np.asarray(tokens, dtype=np.int64)
    embed = np.asarray(get("token_embd.weight"), dtype=np.float32)
    x = embed[tokens]
    positions = np.arange(cache.pos, cache.pos + tokens.shape[0])
    for layer in range(shape.layers):
        prefix = f"blk.{layer}."
        normed = rms_norm(x, get(prefix + "attn_norm.weight"), shape.eps)
        q = _proj(normed, get(prefix + "attn_q.weight"), shape.heads, shape.head_dim)
        k = _proj(normed, get(prefix + "attn_k.weight"), shape.kv_heads, shape.head_dim)
        v = _proj(normed, get(prefix + "attn_v.weight"), shape.kv_heads, shape.head_dim)
        if shape.qk_norm:
            q = rms_norm(q, get(prefix + "attn_q_norm.weight"), shape.eps)
            k = rms_norm(k, get(prefix + "attn_k_norm.weight"), shape.eps)
        q, k = rope(q, k, positions, shape.rope_theta)
        k_all = np.concatenate([cache.k[layer], k], axis=0)
        v_all = np.concatenate([cache.v[layer], v], axis=0)
        attn = gqa(q, k_all, v_all).reshape(tokens.shape[0], -1)
        cache.k[layer] = k_all
        cache.v[layer] = v_all
        out_w = np.asarray(get(prefix + "attn_output.weight"), dtype=np.float32)
        x = x + attn @ out_w.T
        normed = rms_norm(x, get(prefix + "ffn_norm.weight"), shape.eps)
        x = x + swiglu(
            normed, get(prefix + "ffn_gate.weight"), get(prefix + "ffn_up.weight"), get(prefix + "ffn_down.weight"),
        )
    cache.pos += int(tokens.shape[0])
    x = rms_norm(x, get("output_norm.weight"), shape.eps)
    head_name = "token_embd.weight" if shape.tied else "output.weight"
    return x @ np.asarray(get(head_name), dtype=np.float32).T


def _proj(x, weight, heads, head_dim):
    projected = x @ np.asarray(weight, dtype=np.float32).T
    return projected.reshape(-1, heads, head_dim)


def forward(get, shape, tokens):
    """Prefill logits, float32, shape (seq, vocab). Same values as one `step` on an empty cache."""
    return step(get, shape, tokens, KVCache(shape))


def greedy(get, shape, tokens, max_tokens):
    """Prefill once, then append argmax tokens from the cached K and V."""
    ids = [int(token) for token in tokens]
    cache = KVCache(shape)
    logits = step(get, shape, np.asarray(ids, dtype=np.int64), cache)
    for _ in range(max_tokens):
        nxt = int(np.argmax(logits[-1]))
        ids.append(nxt)
        logits = step(get, shape, np.asarray([nxt], dtype=np.int64), cache)
    return ids
