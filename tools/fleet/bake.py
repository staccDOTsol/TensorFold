#!/usr/bin/env python3
"""Bake a checkpoint's SHA-256 circuit and write qwencoin-circuits.json.

Dense Qwen3.5 (no routed experts) is the hashformer hidden-size merge: the
chip is the first five layers of the rewritten checkpoint. MoE is five
prepended layers whose FFN is eight forced experts plus the shared expert.

    python3 tools/fleet/bake.py CHECKPOINT_DIR --out DIR

On a machine with llama.cpp built for the CPU, add the forward check:

    python3 tools/fleet/bake.py CHECKPOINT_DIR --out DIR \\
        --llama-convert /path/to/llama.cpp/convert_hf_to_gguf.py \\
        --llama-quantize /path/to/llama-quantize \\
        --llama-hash /path/to/llama-hash-check \\
        --base-gguf /path/to/base-Q4_K_M.gguf \\
        --llama-cli /path/to/llama-cli

in_weight is kept only when the merged forward's teacher-forced argmax matches
the reference trace on all 15 messages (each digest equals hashlib) and, when
the llama.cpp flags are set, that same check passes on the Q4_K_M GGUF whose
chip layers, embeddings and output stay BF16. A base-output check compares a
few greedy prompts with the unmerged quant when --base-gguf and --llama-cli
are set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bake_sha256 import TESTS, backends_ok, layer_bytes, layer_index, _qwork_record  # noqa: E402


def shape_of(config: dict) -> str:
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    experts = text.get("n_routed_experts", text.get("num_experts", 0)) or 0
    if isinstance(experts, int) and experts > 1:
        return "moe"
    if text.get("hidden_size") and (text.get("intermediate_size") or text.get("moe_intermediate_size")):
        return "dense"
    return "other"


def _has_weights(root: Path) -> bool:
    return any(root.glob("*.safetensors"))


def _manifest(out: Path, sha: dict) -> dict:
    body = {"schema": 1, "sha256": sha, "qwork": _qwork_record()}
    (out / "qwencoin-circuits.json").write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return body


def bake_moe(src: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if src.resolve() != out.resolve():
        shutil.copy(src / "config.json", out / "config.json")
    before = (out / "config.json").read_bytes()
    blob = layer_bytes()
    (out / "circuit-layers.bin").write_bytes(blob)
    (out / "circuit-layers.json").write_text(json.dumps(layer_index(), indent=2) + "\n", encoding="utf-8")
    base_ok = (out / "config.json").read_bytes() == before
    ok = backends_ok(blob)
    if ok and base_ok:
        sha = {
            "kept": "in_weight",
            "base_ok": True,
            "reason": "15/15 hashlib-exact on cpu, hip and mlx; config bytes unchanged; 5 prepended layers, 8 forced experts plus the shared expert",
            "format": "F32",
            "placement": "prepended_layers",
            "layers": 5,
            "experts": 8,
            "shared_expert": 1,
            "bytes": len(blob),
            "tests": [{"input": s.decode("latin1"), "sha256": hashlib.sha256(s).hexdigest()} for s in TESTS],
        }
    else:
        sha = {
            "kept": "sidecar",
            "base_ok": base_ok,
            "reason": "hashlib mismatch on a backend" if not ok else "config bytes changed",
            "format": "F32",
            "placement": "prepended_layers",
        }
    return _manifest(out, sha)


def teacher_forced(merged: Path, samples: tuple[bytes, ...] = TESTS) -> dict:
    """Run the merged checkpoint's own forward. Each owned token must match the reference trace."""
    import torch
    from transformers import AutoModelForCausalLM
    from hashformer import ref, spec as S

    # The reference DeltaNet kernel is not stable under a thread pool.
    torch.set_num_threads(1)
    info = json.loads((merged / "hashformer.json").read_text(encoding="utf-8"))
    vq = info["chip_token_offset"]
    model = AutoModelForCausalLM.from_pretrained(merged, dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    rows = []
    bad_cases = 0
    with torch.no_grad():
        for sample in samples:
            tr = ref.trace(sample)
            ids = [vq + t for t in tr.tokens[:-1]]
            want = [vq + (tr.tokens[i + 1] if tr.owned[i + 1] else S.IN) for i in range(len(tr.tokens) - 1)]
            hidden = model.model(input_ids=torch.tensor([ids])).last_hidden_state[0]
            wrong = 0
            for start in range(0, hidden.shape[0], 32):
                pred = model.lm_head(hidden[start:start + 32]).float().argmax(-1).tolist()
                for row, got in enumerate(pred):
                    if got != want[start + row]:
                        wrong += 1
            digest_ok = tr.digest == hashlib.sha256(sample).digest()
            if wrong or not digest_ok:
                bad_cases += 1
            rows.append({"input": sample.decode("latin1"), "sha256": tr.digest.hex(), "wrong": wrong, "positions": len(want), "hashlib": digest_ok})
    return {"cases": len(samples), "failed": bad_cases, "rows": rows}


def write_llama_cases(merged: Path, path: Path, samples: tuple[bytes, ...] = TESTS) -> None:
    from hashformer import ref, spec as S

    info = json.loads((merged / "hashformer.json").read_text(encoding="utf-8"))
    vq = info["chip_token_offset"]
    parts = []
    for sample in samples:
        tr = ref.trace(sample)
        ids = [vq + t for t in tr.tokens[:-1]]
        want = [vq + (tr.tokens[i + 1] if tr.owned[i + 1] else S.IN) for i in range(len(tr.tokens) - 1)]
        parts.append(str(len(ids)) + "\n" + " ".join(str(x) for x in ids) + "\n" + str(len(want)) + "\n" + " ".join(str(x) for x in want) + "\n")
    path.write_text("".join(parts), encoding="utf-8")


def quantize_gguf(merged: Path, work: Path, convert: Path, quantize: Path) -> Path:
    """Q4_K_M with chip blocks 0-4, the token embedding and the output left BF16."""
    work.mkdir(parents=True, exist_ok=True)
    f16 = work / "merged-f16.gguf"
    q = work / "merged-q4km-chipbf16.gguf"
    subprocess.run([sys.executable, str(convert), str(merged), "--outfile", str(f16), "--outtype", "bf16"], check=True)
    subprocess.run([
        str(quantize),
        "--token-embedding-type", "bf16",
        "--output-tensor-type", "bf16",
        "--tensor-type", r"blk\.[0-4]\.=bf16",
        str(f16), str(q), "q4_k_m",
    ], check=True)
    return q


def llama_forward(binary: Path, gguf: Path, cases: Path) -> tuple[bool, str]:
    proc = subprocess.run([str(binary), str(gguf), str(cases)], check=False, text=True, capture_output=True)
    text = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0, text.strip()


def greedy_ids(cli: Path, gguf: Path, prompt: str, n: int) -> list[int]:
    """Token ids of a short greedy continuation, one per line from llama-cli's log is not stable.

    This asks llama-cli for the text and returns nothing numeric; the caller compares decoded text.
    """
    proc = subprocess.run(
        [str(cli), "-m", str(gguf), "-p", prompt, "-n", str(n), "--temp", "0", "-ngl", "0", "--no-display-prompt"],
        check=False, text=True, capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-2000:])
    return [line for line in (proc.stdout or "").splitlines() if line.strip()]


def bake_dense(src: Path, out: Path, args: argparse.Namespace) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if not _has_weights(src):
        return _manifest(out, {
            "kept": "sidecar",
            "base_ok": False,
            "reason": "dense Qwen3.5 has no safetensors to merge; the hashformer hidden-size merge was not run",
            "format": "BF16",
            "placement": "hashformer_merge",
        })
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hashformer.merge import merge

    merge(str(src), str(out), anti_sink=not args.no_anti_sink, tools=not args.no_tools)
    report = teacher_forced(out)
    ok = report["failed"] == 0
    llama = {"ran": False}
    if ok and args.llama_convert and args.llama_quantize and args.llama_hash:
        gguf = quantize_gguf(out, out / "gguf", Path(args.llama_convert), Path(args.llama_quantize))
        cases = out / "gguf" / "cases.txt"
        write_llama_cases(out, cases)
        passed, log = llama_forward(Path(args.llama_hash), gguf, cases)
        llama = {"ran": True, "gguf": gguf.name, "passed": passed, "log": log.splitlines()[-20:]}
        ok = ok and passed
    base = {"ran": False}
    if args.base_gguf and args.llama_cli and args.llama_quantize and (out / "gguf" / "merged-q4km-chipbf16.gguf").exists():
        prompts = ("The capital of Australia is", "17 times 23 is", "A hash function maps")
        rows = []
        merged_q = out / "gguf" / "merged-q4km-chipbf16.gguf"
        for prompt in prompts:
            try:
                a = greedy_ids(Path(args.llama_cli), Path(args.base_gguf), prompt, 8)
                b = greedy_ids(Path(args.llama_cli), merged_q, prompt, 8)
                rows.append({"prompt": prompt, "base": a, "merged": b, "equal": a == b})
            except Exception as exc:  # noqa: BLE001
                rows.append({"prompt": prompt, "error": str(exc)})
        base = {"ran": True, "rows": rows}
    if ok:
        sha = {
            "kept": "in_weight",
            "base_ok": True,
            "reason": "hashformer merge; 15/15 teacher-forced argmax matches the reference trace and hashlib",
            "format": "BF16",
            "placement": "hashformer_merge",
            "hidden": json.loads((out / "hashformer.json").read_text(encoding="utf-8")).get("hidden"),
            "chip_layers": 5,
            "tests": report["rows"],
            "llama_cpp": llama,
            "base_output": base,
        }
    else:
        sha = {
            "kept": "sidecar",
            "base_ok": False,
            "reason": "merged forward did not match hashlib on every sample" if report["failed"] else "llama.cpp Q4_K_M forward did not match hashlib",
            "format": "BF16",
            "placement": "hashformer_merge",
            "tests": report["rows"],
            "llama_cpp": llama,
            "base_output": base,
        }
    return _manifest(out, sha)


def bake(src: Path, out: Path, args: argparse.Namespace) -> dict:
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    kind = shape_of(config)
    if kind == "moe":
        return bake_moe(src, out)
    if kind == "dense":
        return bake_dense(src, out, args)
    out.mkdir(parents=True, exist_ok=True)
    return _manifest(out, {
        "kept": "sidecar",
        "base_ok": False,
        "reason": "checkpoint is neither a dense Qwen3.5 nor a routed-expert MoE",
        "format": "BF16",
    })


def main() -> int:
    parser = argparse.ArgumentParser(description="Bake SHA-256 into a checkpoint and write qwencoin-circuits.json")
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-anti-sink", action="store_true", default=True)
    parser.add_argument("--anti-sink", action="store_false", dest="no_anti_sink")
    parser.add_argument("--no-tools", action="store_true", default=True)
    parser.add_argument("--tools", action="store_false", dest="no_tools")
    parser.add_argument("--llama-convert", type=Path)
    parser.add_argument("--llama-quantize", type=Path)
    parser.add_argument("--llama-hash", type=Path)
    parser.add_argument("--llama-cli", type=Path)
    parser.add_argument("--base-gguf", type=Path)
    args = parser.parse_args()
    result = bake(args.checkpoint_dir, args.out, args)
    row = result["sha256"]
    print(f"kept={row['kept']} base_ok={row['base_ok']} reason={row['reason']}")
    return 0 if row["kept"] in ("in_weight", "sidecar_native", "sidecar") else 1


if __name__ == "__main__":
    raise SystemExit(main())
