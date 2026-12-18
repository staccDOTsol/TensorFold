"""Check the Apple backends against llama.cpp on one GGUF: top-1 agreement, KL(ref || ours), greedy match, tok/s.

usage: python compare_llama.py MODEL.gguf --ref ./llama_ref [--backends mlx,mps] [--gen 64] [--dtype float16]
The llama.cpp side is scripts/apple/llama_ref.c built against libllama; both sides see llama.cpp's token ids.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "tensorfold_backends"))


def log_softmax(x):
    x = x.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def metrics(ref, got):
    lr, lg = log_softmax(ref), log_softmax(got)
    kl = (np.exp(lr) * (lr - lg)).sum(axis=-1)
    agree = (ref.argmax(-1) == got.argmax(-1))
    return {"positions": int(ref.shape[0]), "top1_agree": float(agree.mean()), "kl_mean": float(kl.mean()),
            "kl_p99": float(np.quantile(kl, 0.99)), "kl_max": float(kl.max())}


def greedy_match(ref, got):
    first = next((i for i, (a, b) in enumerate(zip(ref, got)) if a != b), None)
    return {"equal": list(ref) == list(got), "first_mismatch": first, "tokens": len(ref)}


def run_mlx(model, tokens, gen, dtype):
    from tensorfold_backends.mlx_gguf import MlxGGUF
    m = MlxGGUF(model, dtype=dtype, context=len(tokens) + gen + 8)
    logits = np.array(m.forward(tokens))
    m.greedy(tokens[:16], 8)  # warm the kernels
    g = m.greedy(tokens, gen)
    return logits, g, {"kinds": dict(m.kinds), "expanded": m.expanded, "resident_bytes": m.resident_bytes,
                       "load_seconds": round(m.load_seconds, 2), "dtype": dtype}


def run_mps(model, tokens, gen, resident):
    import torch
    from tensorfold_backends.mps_backend import MpsBackend
    from tensorfold_backends.torch_ops import TorchKV, _step_mps
    t0 = time.perf_counter()
    loaded = MpsBackend().load(model, device="mps", resident=resident)
    load_s = time.perf_counter() - t0
    w, shape = loaded.weights, loaded.shape

    def fresh():
        return TorchKV(torch, shape, torch.device("mps"), torch.float16)

    with torch.no_grad():
        logits = _step_mps(torch, w, shape, tokens, fresh()).float().cpu().numpy()
        cache = fresh()
        torch.mps.synchronize()
        t1 = time.perf_counter()
        out = [int(torch.argmax(_step_mps(torch, w, shape, tokens, cache)[-1]).item())]
        t2 = time.perf_counter()
        for _ in range(gen - 1):
            out.append(int(torch.argmax(_step_mps(torch, w, shape, [out[-1]], cache)[-1]).item()))
        t3 = time.perf_counter()
    g = {"ids": out, "prefill_seconds": t2 - t1, "prefill_tps": len(tokens) / (t2 - t1),
         "decode_seconds": t3 - t2, "decode_tps": (gen - 1) / (t3 - t2)}
    return logits, g, {"resident": resident, "load_seconds": round(load_s, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--prompt-file", default=str(Path(__file__).with_name("ref_prompt.txt")))
    ap.add_argument("--backends", default="mlx,mps")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--mps-resident", default="packed")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        prefix = str(Path(tmp) / "ref")
        res = subprocess.run([args.ref, args.model, args.prompt_file, prefix, str(args.gen)], check=True,
                             capture_output=True, text=True)
        ref_perf = json.loads(res.stdout.strip().splitlines()[-1])
        tokens = np.fromfile(prefix + ".tokens", dtype=np.int32).tolist()
        ref_logits = np.fromfile(prefix + ".logits", dtype=np.float32).reshape(len(tokens), -1)
        ref_gen = np.fromfile(prefix + ".gen", dtype=np.int32).tolist()
    report = {"model": Path(args.model).name, "llama_cpp": ref_perf, "backends": {}}
    for name in [b for b in args.backends.split(",") if b]:
        if name == "mlx":
            logits, g, extra = run_mlx(args.model, tokens, args.gen, args.dtype)
        elif name == "mps":
            logits, g, extra = run_mps(args.model, tokens, args.gen, args.mps_resident)
        else:
            raise SystemExit(f"unknown backend {name}")
        row = {"teacher_forced": metrics(ref_logits, logits[:, :ref_logits.shape[1]]),
               "greedy_vs_llama": greedy_match(ref_gen, g["ids"]),
               "prefill_tps": round(g["prefill_tps"], 2), "decode_tps": round(g["decode_tps"], 2)}
        row.update(extra)
        report["backends"][name] = row
        print(json.dumps({name: row}), flush=True)
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
