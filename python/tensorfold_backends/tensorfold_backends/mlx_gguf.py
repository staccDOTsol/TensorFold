"""MLX decode of a quantized Qwen3 or Llama GGUF on Apple Silicon. Weights stay quantized on the GPU.

Q8_0, Q4_0, Q4_1, Q4_K and Q5_K blocks repack bit-exactly into MLX affine groups of 32 (the same integers,
scales d*sc and biases -dmin*m) and run through mx.quantized_matmul. Q6_K uses 16-wide sub-blocks, which MLX
affine groups cannot express, so its GGUF bytes stay resident on the GPU and a compiled MLX graph expands one
matrix per matmul. Other quant types are expanded once at load and reported in `expanded`.
"""

import math
import time
from collections import Counter

import numpy as np

from . import dense
from .errors import BackendUnavailable, UnsupportedDtype
from .ggml_types import F16, F32, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0, refuse_storage, type_name
from .gguf_dequant import dequantize_tensor
from .gguf_file import read_gguf
from .gguf_tokenizer import GGUFTokenizer

GROUP = 32
LOSSLESS = {Q8_0: 8, Q4_0: 4, Q4_1: 4, Q4_K: 4, Q5_K: 5}


def _mx():
    try:
        import mlx.core as mx
    except ImportError as exc:
        raise BackendUnavailable("the MLX GGUF path needs mlx on Apple Silicon") from exc
    return mx


def _f16col(blocks, lo):
    return np.ascontiguousarray(blocks[:, lo:lo + 2]).view("<f2").astype(np.float32)


def _k_scales(blocks):
    n = blocks.shape[0]
    scales = blocks[:, 4:16].reshape(n, 3, 4)
    low, mins, mixed = scales[:, 0], scales[:, 1], scales[:, 2]
    sc = np.concatenate([low & 0x3F, (mixed & 0x0F) | ((low >> 2) & 0x30)], axis=1)
    mn = np.concatenate([mins & 0x3F, (mixed >> 4) | ((mins >> 2) & 0x30)], axis=1)
    return sc.astype(np.float32), mn.astype(np.float32)


def _nibbles(qs, chunks):
    """(n, chunks*32) bytes -> (n, chunks*64) values: low nibbles of a 32-byte chunk, then its high nibbles."""
    n = qs.shape[0]
    qs = qs.reshape(n, chunks, 1, 32)
    return np.concatenate([qs & 0x0F, qs >> 4], axis=2).reshape(n, chunks * 64)


def repack_blocks(ggml_type, blocks):
    """Integers (n, block) uint8 in element order, plus float32 scale and bias per group of 32."""
    n = blocks.shape[0]
    if ggml_type == Q8_0:
        d = _f16col(blocks, 0)
        q = (blocks[:, 2:].view(np.int8).astype(np.int16) + 128).astype(np.uint8)
        return q, d, -128.0 * d
    if ggml_type == Q4_0:
        d = _f16col(blocks, 0)
        return _legacy_nibbles(blocks[:, 2:18]), d, -8.0 * d
    if ggml_type == Q4_1:
        d = _f16col(blocks, 0)
        m = _f16col(blocks, 2)
        return _legacy_nibbles(blocks[:, 4:20]), d, m
    if ggml_type in (Q4_K, Q5_K):
        d = _f16col(blocks, 0)
        dmin = _f16col(blocks, 2)
        sc, mn = _k_scales(blocks)
        if ggml_type == Q4_K:
            q = _nibbles(blocks[:, 16:144], 4)
        else:
            low = _nibbles(blocks[:, 48:176], 4).reshape(n, 8, 32)
            qh = blocks[:, 16:48].reshape(n, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 8, 1)
            q = (low | ((qh & 1) << 4)).reshape(n, 256)
        return q, d * sc, -(dmin * mn)
    raise UnsupportedDtype(f"{type_name(ggml_type)} has no exact MLX affine form")


def _legacy_nibbles(qs):
    """Q4_0/Q4_1: byte j holds element j in its low nibble and element j+16 in its high nibble."""
    return np.concatenate([qs & 0x0F, qs >> 4], axis=1)


def pack_bits(q, bits):
    """Little-endian bitstream per row, as uint32 words. This is mx.quantize's packing for 2..8 bits."""
    rows, cols = q.shape
    k = 8 // math.gcd(8, bits)
    nbytes = k * bits // 8
    out = np.empty((rows, cols * bits // 8), dtype=np.uint8)
    shifts = np.arange(k, dtype=np.uint64) * np.uint64(bits)
    step = max(1, (1 << 22) // max(cols, 1))
    for r0 in range(0, rows, step):
        part = q[r0:r0 + step].astype(np.uint64).reshape(-1, cols // k, k)
        acc = np.ascontiguousarray((part << shifts).sum(axis=-1, dtype=np.uint64))
        out[r0:r0 + step] = acc[..., None].view(np.uint8)[..., :nbytes].reshape(part.shape[0], -1)
    return out.view("<u4")


def _q6k_parts(blocks, rows, cols):
    bpr = cols // 256
    ql = blocks[:, :128].reshape(rows, bpr, 128)
    qh = blocks[:, 128:192].reshape(rows, bpr, 64)
    sc = blocks[:, 192:208].view(np.int8).reshape(rows, bpr, 16)
    d = _f16col(blocks, 208).reshape(rows, bpr, 1)
    return ql, qh, sc, d


def _q6k_expand(mx, ql, qh, sc, d):
    """Q6_K -> float32 matrix, the same arithmetic as gguf_dequant.dequant_q6_k."""
    lead = ql.shape[:-1]
    n = 1
    for size in lead:
        n *= size
    ql = ql.reshape(n, 2, 1, 64)
    lo = (ql >> mx.array([0, 4], dtype=mx.uint8).reshape(1, 1, 2, 1)) & 0x0F
    qh = qh.reshape(n, 2, 1, 32)
    hi = (qh >> mx.array([0, 2, 4, 6], dtype=mx.uint8).reshape(1, 1, 4, 1)) & 0x03
    q = (lo.reshape(n, 8, 32).astype(mx.int16) | (hi.reshape(n, 8, 32).astype(mx.int16) << 4)) - 32
    scale = d.reshape(n, 1) * sc.reshape(n, 16).astype(mx.float32)
    w = scale.reshape(n, 16, 1) * q.reshape(n, 16, 16).astype(mx.float32)
    return w.reshape(*lead[:-1], -1)


_Q6K_MATVEC = """
    uint gid = thread_position_in_grid.x;
    uint row = gid / 32;
    uint lane = gid % 32;
    if (row >= q6_rows) return;
    float acc = 0.0f;
    for (uint b = 0; b < q6_bpr; ++b) {
        uint blk = row * q6_bpr + b;
        float dd = d[blk];
        uint base = b * 256;
        for (uint hf = 0; hf < 2; ++hf) {
            uint8_t qa = ql[blk * 128 + hf * 64 + lane];
            uint8_t qb = ql[blk * 128 + hf * 64 + lane + 32];
            uint8_t hh = qh[blk * 64 + hf * 32 + lane];
            int q1 = int((qa & 0xF) | ((hh & 3) << 4)) - 32;
            int q2 = int((qb & 0xF) | (((hh >> 2) & 3) << 4)) - 32;
            int q3 = int((qa >> 4) | (((hh >> 4) & 3) << 4)) - 32;
            int q4 = int((qb >> 4) | (((hh >> 6) & 3) << 4)) - 32;
            uint is = blk * 16 + hf * 8 + lane / 16;
            uint e = base + hf * 128 + lane;
            acc += dd * (float(sc[is]) * float(q1) * float(x[e]) + float(sc[is + 2]) * float(q2) * float(x[e + 32])
                       + float(sc[is + 4]) * float(q3) * float(x[e + 64]) + float(sc[is + 6]) * float(q4) * float(x[e + 96]));
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
"""


class _Cache:
    def __init__(self, mx, shape, context, dtype):
        size = (1, shape.kv_heads, context, shape.head_dim)
        self.k = [mx.zeros(size, dtype=dtype) for _ in range(shape.layers)]
        self.v = [mx.zeros(size, dtype=dtype) for _ in range(shape.layers)]
        self.pos = 0
        self.context = context


class MlxGGUF:
    """A GGUF opened onto the Apple GPU. `kinds` counts tensors by how they are held."""

    def __init__(self, path, *, dtype="float16", context=4096):
        mx = _mx()
        self.mx = mx
        self.path = str(path)
        self.dtype = getattr(mx, dtype)
        self.context = int(context)
        gguf = read_gguf(path)
        names = {info.name: info for info in gguf.tensors}
        self.shape = dense.shape_from_tensors(set(names), gguf.metadata)
        embed = names["token_embd.weight"].shape
        self.shape.vocab, self.shape.hidden = int(embed[0]), int(embed[1])
        self.shape.intermediate = int(names["blk.0.ffn_gate.weight"].shape[0])
        self.metadata = gguf.metadata
        self.tokenizer = GGUFTokenizer(gguf.metadata)
        self.kinds = Counter()
        self.expanded = []
        self.w = {}
        self.resident_bytes = 0
        started = time.perf_counter()
        with open(path, "rb") as handle:
            for info in gguf.tensors:
                self.w[info.name] = self._upload(info, gguf.read_tensor(info, handle))
        mx.eval([a for entry in self.w.values() for a in entry[1:] if isinstance(a, mx.array)])
        self.load_seconds = time.perf_counter() - started
        dt = self.dtype
        self._q6k = mx.compile(lambda ql, qh, sc, d: _q6k_expand(mx, ql, qh, sc, d).astype(dt))
        self._q6k_kernel = mx.fast.metal_kernel(
            name="tensorfold_q6k_matvec", input_names=["ql", "qh", "sc", "d", "x"], output_names=["out"],
            source=_Q6K_MATVEC)

    def _q6k_matvec(self, x, ql, qh, sc, d):
        """One activation row against packed Q6_K, read straight from the GGUF bytes on the GPU."""
        rows, bpr = ql.shape[0], ql.shape[1]
        out = self._q6k_kernel(
            inputs=[ql, qh, sc, d, x.reshape(-1)], template=[("q6_bpr", bpr), ("q6_rows", rows)],
            grid=(32 * rows, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(rows,)], output_dtypes=[self.mx.float32])[0]
        return out.astype(self.dtype).reshape(1, rows)

    def _upload(self, info, raw):
        mx = self.mx
        kind = info.ggml_type
        if len(info.shape) == 1 or kind in (F32, F16):
            refuse_storage(kind, len(info.shape), info.name)
            self.kinds["vector"] += 1
            values = dequantize_tensor(info, raw)
            self.resident_bytes += values.size * 2
            return ("vector", mx.array(values).astype(self.dtype))
        rows, cols = int(info.shape[0]), int(np.prod(info.shape[1:]))
        blocks = np.frombuffer(raw, dtype=np.uint8)
        if kind in LOSSLESS:
            from .ggml_types import TYPE_SIZE
            blocks = blocks.reshape(-1, TYPE_SIZE[kind][1])
            q, scale, bias = repack_blocks(kind, blocks)
            bits = LOSSLESS[kind]
            packed = pack_bits(q.reshape(rows, cols), bits)
            scale = scale.reshape(rows, cols // GROUP)
            bias = bias.reshape(rows, cols // GROUP)
            self.kinds[f"{type_name(kind)}->mlx{bits}"] += 1
            self.resident_bytes += packed.nbytes + 2 * scale.size * np.dtype(np.float16 if self.dtype == mx.float16 else np.float32).itemsize
            np_dt = np.float32 if self.dtype == mx.float32 else np.float16
            return ("q", mx.array(packed), mx.array(scale.astype(np_dt)), mx.array(bias.astype(np_dt)), bits)
        if kind == Q6_K:
            parts = _q6k_parts(blocks.reshape(-1, 210), rows, cols)
            self.kinds["Q6_K->packed"] += 1
            self.resident_bytes += len(raw) + parts[3].size * 2
            return ("q6k",) + tuple(mx.array(np.ascontiguousarray(p)) for p in parts)
        refuse_storage(kind, len(info.shape), info.name)
        self.kinds[f"{type_name(kind)}->expanded"] += 1
        self.expanded.append(info.name)
        values = dequantize_tensor(info, raw).reshape(rows, cols)
        self.resident_bytes += values.size * 2
        return ("dense", mx.array(values).astype(self.dtype))

    def linear(self, x, name):
        mx = self.mx
        entry = self.w[name]
        if entry[0] == "q":
            return mx.quantized_matmul(x, entry[1], entry[2], entry[3], transpose=True, group_size=GROUP, bits=entry[4])
        if entry[0] == "q6k":
            if x.shape[0] == 1:
                return self._q6k_matvec(x, *entry[1:])
            return x @ self._q6k(*entry[1:]).T
        return x @ entry[1].T

    def rows(self, name, ids):
        mx = self.mx
        entry = self.w[name]
        if entry[0] == "q":
            return mx.dequantize(entry[1][ids], entry[2][ids], entry[3][ids], group_size=GROUP, bits=entry[4]).astype(self.dtype)
        if entry[0] == "q6k":
            return self._q6k(*(part[ids] for part in entry[1:]))
        return entry[1][ids]

    def new_cache(self, context=None):
        return _Cache(self.mx, self.shape, context or self.context, self.dtype)

    def step(self, token_ids, cache, all_logits=False):
        """Logits (float32) for the new tokens; appends their K and V."""
        mx = self.mx
        s = self.shape
        ids = mx.array([int(t) for t in token_ids], dtype=mx.int32)
        n = ids.shape[0]
        pos = cache.pos
        if pos + n > cache.context:
            raise UnsupportedDtype(f"context {cache.context} is shorter than {pos + n} tokens")
        mask = None
        if n > 1:
            mask = mx.arange(pos + n)[None, :] <= (pos + mx.arange(n))[:, None]
        x = self.rows("token_embd.weight", ids)
        vec = lambda name: self.w[name][1]
        for layer in range(s.layers):
            p = f"blk.{layer}."
            h = mx.fast.rms_norm(x, vec(p + "attn_norm.weight"), s.eps)
            q = self.linear(h, p + "attn_q.weight").reshape(n, s.heads, s.head_dim)
            k = self.linear(h, p + "attn_k.weight").reshape(n, s.kv_heads, s.head_dim)
            v = self.linear(h, p + "attn_v.weight").reshape(n, s.kv_heads, s.head_dim)
            if s.qk_norm:
                q = mx.fast.rms_norm(q, vec(p + "attn_q_norm.weight"), s.eps)
                k = mx.fast.rms_norm(k, vec(p + "attn_k_norm.weight"), s.eps)
            q = mx.fast.rope(q.transpose(1, 0, 2)[None], s.head_dim, traditional=False, base=s.rope_theta, scale=1.0, offset=pos)
            k = mx.fast.rope(k.transpose(1, 0, 2)[None], s.head_dim, traditional=False, base=s.rope_theta, scale=1.0, offset=pos)
            v = v.transpose(1, 0, 2)[None]
            cache.k[layer][:, :, pos:pos + n, :] = k
            cache.v[layer][:, :, pos:pos + n, :] = v
            keys = cache.k[layer][:, :, :pos + n, :]
            values = cache.v[layer][:, :, :pos + n, :]
            o = mx.fast.scaled_dot_product_attention(q, keys, values, scale=s.head_dim ** -0.5, mask=mask)
            o = o[0].transpose(1, 0, 2).reshape(n, s.heads * s.head_dim)
            x = x + self.linear(o, p + "attn_output.weight")
            h = mx.fast.rms_norm(x, vec(p + "ffn_norm.weight"), s.eps)
            gate = self.linear(h, p + "ffn_gate.weight")
            up = self.linear(h, p + "ffn_up.weight")
            x = x + self.linear(gate * mx.sigmoid(gate) * up, p + "ffn_down.weight")
        cache.pos = pos + n
        h = mx.fast.rms_norm(x if all_logits else x[-1:], vec("output_norm.weight"), s.eps)
        head = "token_embd.weight" if s.tied else "output.weight"
        return self.linear(h, head).astype(mx.float32)

    def forward(self, token_ids):
        """Teacher-forced logits for every position, float32 (seq, vocab)."""
        cache = self.new_cache(max(len(token_ids), 1))
        logits = self.step(token_ids, cache, all_logits=True)
        self.mx.eval(logits)
        return logits

    def greedy(self, token_ids, max_tokens):
        """`max_tokens` argmax ids after one prefill; the last id is not fed back. Returns ids and timings."""
        mx = self.mx
        cache = self.new_cache(len(token_ids) + max_tokens + 1)
        t0 = time.perf_counter()
        logits = self.step(token_ids, cache)
        nxt = mx.argmax(logits[-1])
        mx.eval(nxt)
        t1 = time.perf_counter()
        out = [int(nxt.item())]
        for _ in range(max_tokens - 1):
            logits = self.step([out[-1]], cache)
            nxt = mx.argmax(logits[-1])
            out.append(int(nxt.item()))
        t2 = time.perf_counter()
        decode = max(len(out) - 1, 0)
        return {
            "prompt_ids": list(map(int, token_ids)), "ids": out,
            "prefill_seconds": t1 - t0, "prefill_tps": len(token_ids) / max(t1 - t0, 1e-9),
            "decode_seconds": t2 - t1, "decode_tps": decode / max(t2 - t1, 1e-9),
        }
