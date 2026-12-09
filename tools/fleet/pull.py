"""Pull the Qwencoin fleet from the Hugging Face API and write the catalog and matrix.

Usage: python3 tools/fleet/pull.py [--tsv tools/fleet/qwencoin_fleet.tsv]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import urllib.error

from classify import classify
from compat import assess
from hf import fetch_source
from matrix import render
from memory import strix_halo_linux, strix_halo_windows

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TSV = Path(__file__).resolve().parent / "qwencoin_fleet.tsv"
DEFAULT_CATALOG = ROOT / "docs" / "fleet" / "qwencoin-catalog.json"
DEFAULT_MATRIX = ROOT / "docs" / "fleet" / "compatibility.md"
BACKENDS = ("rocm", "mps", "mlx", "cpu")


def rebuild(catalog: Path, matrix: Path) -> int:
    """Reclassify stored evidence. Use after a classifier change, without calling the Hub."""
    payload = json.loads(catalog.read_text(encoding="utf-8"))
    windows = strix_halo_windows()
    linux = strix_halo_linux()
    rows = [_row(item["evidence"], windows, linux) for item in payload["models"]]
    payload["models"] = rows
    catalog.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    matrix.write_text(render(rows), encoding="utf-8")
    print(f"rebuilt {len(rows)} rows")
    return 0


def _row(source: dict, windows, linux) -> dict:
    profile = classify(source)
    cells = {backend: assess(profile, backend, windows) for backend in BACKENDS}
    linux_cell = assess(profile, "rocm", linux)
    return {
        "repo": profile.repo,
        "kind": profile.kind,
        "pipeline": profile.pipeline,
        "tier_note": profile.tier_note,
        "family": profile.family,
        "engine": profile.engine,
        "model_type": profile.model_type,
        "format": profile.format,
        "formats": profile.formats,
        "quantized": profile.quantized,
        "full_precision": profile.full_precision,
        "abliterated": profile.abliterated,
        "base": profile.base,
        "param_count": profile.param_count,
        "bytes_on_disk": profile.bytes_on_disk,
        "weight_bytes": profile.weight_bytes,
        "rocm": cells["rocm"].status,
        "mps": cells["mps"].status,
        "mlx": cells["mlx"].status,
        "cpu": cells["cpu"].status,
        "rocm_linux": linux_cell.status,
        "rocm_registered": cells["rocm"].registered,
        "notes": _notes(profile, cells["rocm"].note, source),
        "card_note": profile.card_note,
        "base_model": source.get("base_model") or "",
        "fetch_error": source.get("fetch_error") or "",
        "evidence": _evidence(source),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify the Qwencoin fleet and write the matrix.")
    parser.add_argument("--tsv", type=Path, default=DEFAULT_TSV)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args(argv)
    if args.rebuild:
        return rebuild(args.catalog, args.matrix)
    rows_in = read_tsv(args.tsv)
    sources = _fetch_all(rows_in, args.workers)
    windows = strix_halo_windows()
    linux = strix_halo_linux()
    rows = [_row(sources[item["repo"]], windows, linux) for item in rows_in]
    payload = {
        "collection": "https://huggingface.co/collections/staccs/qwencoin-universal-models",
        "machine": "strix-halo-gfx1151",
        "windows_hip_bytes": windows.hip_total,
        "physical_bytes": windows.physical,
        "models": rows,
    }
    args.catalog.parent.mkdir(parents=True, exist_ok=True)
    args.catalog.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.matrix.write_text(render(rows), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {args.catalog}")
    print(f"wrote {args.matrix}")
    return 0


def read_tsv(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        while len(parts) < 5:
            parts.append("")
        kind, repo, params, pipeline, note = parts[:5]
        rows.append({
            "kind": kind.strip(),
            "repo": repo.strip(),
            "params": int(params) if params.strip().isdigit() else None,
            "pipeline": pipeline.strip(),
            "note": note.strip(),
        })
    return rows


def _fetch_all(rows: list[dict], workers: int) -> dict[str, dict]:
    found: dict[str, dict] = {}

    def one(row: dict) -> tuple[str, dict]:
        if row["kind"] != "model":
            return row["repo"], {
                "repo": row["repo"],
                "kind": row["kind"],
                "pipeline": row["pipeline"],
                "tier_note": row["note"],
                "config": None,
                "siblings": [],
                "card_text": row["note"],
            }
        try:
            return row["repo"], fetch_source(row["repo"], row)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            return row["repo"], {
                "repo": row["repo"],
                "kind": "model",
                "pipeline": row["pipeline"],
                "tier_note": row["note"],
                "config": None,
                "siblings": [],
                "tsv_params": row["params"],
                "card_text": row["note"],
                "fetch_error": type(exc).__name__,
            }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, row) for row in rows]
        for future in as_completed(futures):
            repo, source = future.result()
            found[repo] = source
            print(repo, flush=True)
    return found


def _notes(profile, kernel_note: str, source: dict) -> str:
    bits = []
    if source.get("fetch_error"):
        bits.append(f"HF fetch failed ({source['fetch_error']})")
    if profile.card_note:
        bits.append(profile.card_note)
    if profile.tier_note and profile.tier_note not in (profile.card_note or ""):
        bits.append(profile.tier_note)
    if kernel_note:
        bits.append(kernel_note)
    if "bf16" in profile.formats and profile.quantized:
        bits.append("repo also carries full-precision shards; selection uses the quant")
    quants = [fmt for fmt in profile.formats if fmt.startswith("gguf-") and fmt not in ("gguf", "gguf-ud")]
    if len(quants) > 1:
        bits.append("GGUF quants in this repo: " + ", ".join(quants[:8]))
    disk = profile.bytes_on_disk
    fit = profile.weight_bytes
    if disk and fit and abs(disk - fit) > max(disk, fit) // 5:
        bits.append(f"on disk {disk / (1024 ** 3):.1f} GiB; fit uses {fit / (1024 ** 3):.1f} GiB")
    return " ".join(bits)[:500]


def _evidence(source: dict) -> dict:
    keys = (
        "repo", "kind", "pipeline", "tier_note", "config", "siblings", "safetensors",
        "gguf", "used_storage", "library", "tags", "base_model", "card_text", "tsv_params",
    )
    return {key: source.get(key) for key in keys if key in source}


if __name__ == "__main__":
    sys.exit(main())
