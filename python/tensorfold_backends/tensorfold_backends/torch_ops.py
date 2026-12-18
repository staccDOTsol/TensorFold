"""Pure PyTorch ops used when a CUDA or HIP kernel is the one a caller named."""

from .errors import BackendUnavailable
from .kernels import refuse_dtype


def torch_ready():
    """True when torch imports. Does not require MPS."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise BackendUnavailable("the PyTorch fallback needs torch") from exc
    return torch


def _as_tensor(torch, value, device, dtype):
    refuse_dtype(getattr(value, "dtype", dtype))
    if torch.is_tensor(value):
        refuse_dtype(value.dtype)
        return value.to(device=device, dtype=dtype)
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else value
    return torch.as_tensor(array, device=device, dtype=dtype)


def rms_norm(x, weight, eps, device="cpu"):
    """RMSNorm in float32, stored back in the activation dtype."""
    torch = _torch()
    xf = _as_tensor(torch, x, device, torch.float32)
    wf = _as_tensor(torch, weight, device, torch.float32)
    var = torch.mean(xf * xf, dim=-1, keepdim=True)
    return xf * torch.rsqrt(var + float(eps)) * wf


def matmul(a, b, device="cpu"):
    """FP32 matmul. Callers that wanted WMMA get this instead."""
    torch = _torch()
    return _as_tensor(torch, a, device, torch.float32) @ _as_tensor(torch, b, device, torch.float32)


def swiglu(x, gate_w, up_w, down_w, device="cpu"):
    """SwiGLU with ordinary linear ops, not a fused CUDA kernel."""
    torch = _torch()
    xf = _as_tensor(torch, x, device, torch.float32)
    gate = xf @ _as_tensor(torch, gate_w, device, torch.float32).T
    up = xf @ _as_tensor(torch, up_w, device, torch.float32).T
    hidden = gate * torch.sigmoid(gate) * up
    return hidden @ _as_tensor(torch, down_w, device, torch.float32).T


def run(name, *args, device="cpu", **kwargs):
    """One fallback. `device='mps'` is only reached after kernels.mps_available() is true."""
    kwargs = dict(kwargs)
    kwargs["device"] = device
    if name == "rms_norm":
        return rms_norm(*args, **kwargs)
    if name == "matmul":
        return matmul(*args, **kwargs)
    if name == "swiglu":
        return swiglu(*args, **kwargs)
    if name in ("rope", "gqa", "moe"):
        from . import dense
        import numpy as np
        torch = _torch()
        converted = [value.detach().cpu().numpy() if torch.is_tensor(value) else value for value in args]
        result = dense.run(name, *converted, **{k: v for k, v in kwargs.items() if k != "device"})
        if isinstance(result, tuple):
            return tuple(torch.as_tensor(np.asarray(part), device=device) for part in result)
        return torch.as_tensor(np.asarray(result), device=device)
    raise BackendUnavailable(f"{name} is not a torch fallback")


class TorchKV:
    """K and V already on the weight device. Decode appends one row and does not re-upload weights."""

    def __init__(self, torch, shape, device, dtype):
        self.k = [None] * shape.layers
        self.v = [None] * shape.layers
        self.pos = 0
        self.torch = torch
        self.device = device
        self.dtype = dtype


def greedy_mps(weights, shape, token_ids, max_tokens):
    """Greedy ids. `weights` are already resident tensors; this does not copy them per token."""
    torch = _torch()
    cache = TorchKV(torch, shape, torch.device("mps"), torch.float16)
    ids = [int(token) for token in token_ids]
    logits = _step_mps(torch, weights, shape, ids, cache)
    for _ in range(max_tokens):
        nxt = int(torch.argmax(logits[-1]).item())
        ids.append(nxt)
        logits = _step_mps(torch, weights, shape, [nxt], cache)
    return ids


def _rms(torch, x, weight, eps):
    xf = x.float()
    var = torch.mean(xf * xf, dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + float(eps)) * weight.float()
    return y.to(dtype=x.dtype)


def _rope(torch, q, k, theta, positions):
    _seq, _heads, dim = q.shape
    half = dim // 2
    freq = torch.pow(float(theta), -torch.arange(0, dim, 2, device=q.device, dtype=torch.float32) / dim)
    ang = positions.to(dtype=torch.float32)[:, None] * freq[None, :]
    cos = torch.cos(ang)[:, None, :]
    sin = torch.sin(ang)[:, None, :]

    def rot(x):
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        return out.to(dtype=x.dtype)

    return rot(q), rot(k)


def _gqa(torch, q, k, v):
    new, heads, dim = q.shape
    total = k.shape[0]
    rep = heads // k.shape[1]
    k = k.repeat_interleave(rep, dim=1)
    v = v.repeat_interleave(rep, dim=1)
    scale = dim ** -0.5
    scores = torch.matmul(q.transpose(0, 1).float(), k.transpose(0, 1).transpose(-1, -2).float()) * scale
    past = total - new
    rows = torch.arange(new, device=q.device) + past
    cols = torch.arange(total, device=q.device)
    blocked = cols.unsqueeze(0) > rows.unsqueeze(1)
    scores = scores.masked_fill(blocked, torch.finfo(torch.float32).min)
    weights = torch.softmax(scores, dim=-1)
    out = torch.matmul(weights, v.transpose(0, 1).float())
    return out.transpose(0, 1).to(dtype=q.dtype)


def _step_mps(torch, weights, shape, token_ids, cache):
    device = cache.device
    tokens = torch.tensor(list(token_ids), device=device, dtype=torch.long)
    if hasattr(weights, "rows"):
        x = weights.rows("token_embd.weight", tokens)
    else:
        x = weights["token_embd.weight"][tokens]
    positions = torch.arange(cache.pos, cache.pos + tokens.shape[0], device=device)
    for layer in range(shape.layers):
        prefix = f"blk.{layer}."
        normed = _rms(torch, x, weights[prefix + "attn_norm.weight"], shape.eps)
        q = (normed @ weights[prefix + "attn_q.weight"].T).reshape(-1, shape.heads, shape.head_dim)
        k = (normed @ weights[prefix + "attn_k.weight"].T).reshape(-1, shape.kv_heads, shape.head_dim)
        v = (normed @ weights[prefix + "attn_v.weight"].T).reshape(-1, shape.kv_heads, shape.head_dim)
        if shape.qk_norm:
            q = _rms(torch, q, weights[prefix + "attn_q_norm.weight"], shape.eps)
            k = _rms(torch, k, weights[prefix + "attn_k_norm.weight"], shape.eps)
        q, k = _rope(torch, q, k, shape.rope_theta, positions)
        k_all = k if cache.k[layer] is None else torch.cat((cache.k[layer], k), dim=0)
        v_all = v if cache.v[layer] is None else torch.cat((cache.v[layer], v), dim=0)
        attn = _gqa(torch, q, k_all, v_all).reshape(x.shape[0], -1)
        cache.k[layer] = k_all
        cache.v[layer] = v_all
        x = x + attn @ weights[prefix + "attn_output.weight"].T
        normed = _rms(torch, x, weights[prefix + "ffn_norm.weight"], shape.eps)
        gate = normed @ weights[prefix + "ffn_gate.weight"].T
        up = normed @ weights[prefix + "ffn_up.weight"].T
        hidden = gate * torch.sigmoid(gate.float()).to(dtype=gate.dtype) * up
        x = x + hidden @ weights[prefix + "ffn_down.weight"].T
    cache.pos += int(tokens.shape[0])
    x = _rms(torch, x, weights["output_norm.weight"], shape.eps)
    head = "token_embd.weight" if shape.tied else "output.weight"
    return (x @ weights[head].T).float()
