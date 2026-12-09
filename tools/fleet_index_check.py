"""Fetch the staccs Hugging Face collections and score seven fleet-index layers.

Strict mode exits 1 when any model is missing a core layer (quantized, tensorfold, deploy).
--baseline with --fail-on-new-gaps exits 1 only for gaps the baseline does not already list.
Requests stay near one per second. HF_TOKEN is optional and is never written to disk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from fleet_index_layers import baseline_document, evaluate, new_gaps, render_csv, render_markdown

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "docs" / "fleet" / "fleet_baseline.json"
COLLECTIONS = "https://huggingface.co/api/collections?owner={owner}&limit=100"
INTERVAL = 1.0


class Hub:
    """One request at a time, with a pause and a backoff on 429 and 5xx."""

    def __init__(self, token: str = "", interval: float = INTERVAL) -> None:
        self.token = token.strip()
        self.interval = interval
        self._next = 0.0

    def get_json(self, url: str) -> dict | list:
        return json.loads(self._read(url).decode("utf-8"))

    def get_text(self, url: str) -> str:
        return self._read(url).decode("utf-8", "replace")

    def _read(self, url: str) -> bytes:
        delay = self.interval
        last: Exception | None = None
        for attempt in range(6):
            self._pace()
            request = urllib.request.Request(url, headers=self._headers())
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    return response.read()
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code == 429 or exc.code >= 500:
                    retry = exc.headers.get("Retry-After") if exc.headers else None
                    time.sleep(int(retry) if retry and str(retry).isdigit() else delay)
                    delay = min(delay * 2, 60)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError) as exc:
                last = exc
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError(f"GET failed after retries: {url}") from last

    def _pace(self) -> None:
        wait = self._next - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._next = time.monotonic() + self.interval

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": "tensorfold-fleet-index", "Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers


def collect(hub: Hub, owner: str) -> list[dict]:
    """Every model in the owner's collections, one row per repo."""
    listing = hub.get_json(COLLECTIONS.format(owner=owner))
    if isinstance(listing, dict):
        listing = listing.get("collections") or listing.get("items") or []
    stubs: dict[str, dict] = {}
    order: list[str] = []
    for entry in listing:
        slug = entry.get("slug")
        if not slug:
            continue
        full = hub.get_json(f"https://huggingface.co/api/collections/{slug}")
        title = full.get("title") or slug
        for item in full.get("items") or []:
            kind = item.get("type") or item.get("repoType")
            repo = item.get("id")
            if kind != "model" or not repo:
                continue
            if repo not in stubs:
                stubs[repo] = {"repo": repo, "collections": []}
                order.append(repo)
            if title not in stubs[repo]["collections"]:
                stubs[repo]["collections"].append(title)
    models = []
    for index, repo in enumerate(order, 1):
        models.append(_model(hub, stubs[repo]))
        print(f"fetched {index}/{len(order)} {repo}", file=sys.stderr, flush=True)
    return models


def _model(hub: Hub, stub: dict) -> dict:
    repo = stub["repo"]
    try:
        payload = hub.get_json(f"https://huggingface.co/api/models/{repo}")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as exc:
        return {**stub, "fetch_error": type(exc).__name__, "tags": [], "card": "", "files": [], "library": "", "config": {}}
    readme = _readme(hub, repo)
    card_data = payload.get("cardData")
    parts = []
    if isinstance(card_data, dict) and card_data:
        parts.append(json.dumps(card_data, ensure_ascii=False)[:20000])
    elif isinstance(card_data, str) and card_data.strip():
        parts.append(card_data[:20000])
    if readme.strip():
        parts.append(readme[:80000])
    files = [item.get("rfilename", "") for item in payload.get("siblings") or [] if item.get("rfilename")]
    config = payload.get("config") if isinstance(payload.get("config"), dict) else {}
    return {
        "repo": repo,
        "collections": stub["collections"],
        "tags": [str(tag) for tag in payload.get("tags") or []],
        "card": "\n".join(parts),
        "files": files,
        "library": payload.get("library_name") or "",
        "config": config,
        "fetch_error": "",
    }


def _readme(hub: Hub, repo: str) -> str:
    try:
        text = hub.get_text(f"https://huggingface.co/{repo}/resolve/main/README.md")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError):
        return ""
    stripped = text.lstrip()
    if stripped.lower().startswith("<!doctype") or stripped.lower().startswith("<html"):
        return ""
    return text


def score(models: list[dict]) -> list[dict]:
    return [evaluate(model) for model in models]


def _summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text)
        if not text.endswith("\n"):
            handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score staccs collection models on the seven fleet layers.")
    parser.add_argument("--owner", default="staccs")
    parser.add_argument("--input", type=Path, help="Read a JSON list of models instead of calling the Hub")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if any model is missing a core layer")
    parser.add_argument("--baseline", type=Path, help="Known gaps JSON")
    parser.add_argument("--fail-on-new-gaps", action="store_true", help="Exit 1 only for gaps absent from --baseline")
    parser.add_argument("--write-baseline", type=Path, help="Write the current gaps and exit 0")
    parser.add_argument("--md", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args(argv)
    if args.fail_on_new_gaps and args.baseline is None:
        parser.error("--fail-on-new-gaps needs --baseline")
    if args.input:
        models = json.loads(args.input.read_text(encoding="utf-8"))
    else:
        token = os.environ.get("HF_TOKEN", "")
        models = collect(Hub(token), args.owner)
    if not models:
        print("no models returned", file=sys.stderr)
        return 1
    results = score(models)
    failing = [result for result in results if result["missing"]]
    strict = bool(args.strict)
    markdown = render_markdown(results, owner=args.owner, strict=strict or bool(failing))
    if args.md:
        args.md.write_text(markdown, encoding="utf-8")
    if args.csv:
        args.csv.write_text(render_csv(results), encoding="utf-8")
    _summary(markdown)
    print(f"models {len(results)}; missing a core layer {len(failing)}")
    if args.write_baseline:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        document = baseline_document(results, args.owner, stamp)
        args.write_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.write_baseline.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.write_baseline} ({document['gap_count']} gaps)")
        return 0
    if args.strict and failing:
        print(f"strict: {len(failing)} models are missing a core layer", file=sys.stderr)
        return 1
    if args.fail_on_new_gaps:
        known = json.loads(args.baseline.read_text(encoding="utf-8"))
        gaps = new_gaps(results, known)
        if gaps:
            print(f"new gaps: {len(gaps)}", file=sys.stderr)
            for repo, layer in gaps[:50]:
                print(f"  {repo} missing {layer}", file=sys.stderr)
            return 1
        print("no new gaps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
