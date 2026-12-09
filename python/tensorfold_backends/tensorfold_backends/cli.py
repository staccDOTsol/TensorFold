"""List, inspect, and generate with the quantized MLX or MPS backend."""

import argparse
import sys

from .catalog import owner_models, rank_models
from .errors import BackendError, UnsupportedDtype
from .memory import M3_PRO_BYTES
from .registry import get, select_backend


def main(argv=None):
    """CLI entry. Returns a process status code. Backend errors print the reason and return 1."""
    try:
        return _main(argv)
    except BackendError as exc:
        print(exc, file=sys.stderr)
        return 1


def _main(argv):
    parser = argparse.ArgumentParser(prog="tensorfold-backends")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="rank the owner's quantized repos for a 36 GB Mac")
    inspect = sub.add_parser("inspect", help="read a config or GGUF header and print the fit")
    inspect.add_argument("model")
    inspect.add_argument("--context", type=int, default=8192)
    inspect.add_argument("--budget-gib", type=float, default=36)
    gen = sub.add_parser("generate", help="greedy decode; MLX takes text, MPS takes token ids")
    gen.add_argument("--backend", choices=("mlx", "mps", "cpu"), default=None,
                     help="omit to pick mlx, then mps, then cpu")
    gen.add_argument("--model", required=True)
    gen.add_argument("--prompt", default="")
    gen.add_argument("--tokens", default="", help="comma-separated token ids for the MPS backend")
    gen.add_argument("--max-tokens", type=int, default=32)
    gen.add_argument("--context", type=int, default=8192)
    gen.add_argument("--trust-repo-code", action="store_true")
    gen.add_argument("--device", default="", help="mps or cpu; default is mps when it exists, else cpu")
    args = parser.parse_args(argv)
    if args.cmd == "list":
        return _list()
    if args.cmd == "inspect":
        return _inspect(args)
    return _generate(args)


def _budget(gib):
    if gib == 36:
        return M3_PRO_BYTES
    return int(gib * 1024 ** 3)


def _list():
    for model, fit in rank_models(owner_models()):
        print(f"{fit.level:12} {model.backend:4} {model.kind:12} {model.repo}")
        for message in fit.messages:
            print(f"  {message}")
    return 0


def _inspect(args):
    backend = get("mps" if str(args.model).endswith(".gguf") else "mlx")
    report = backend.inspect(args.model, context=args.context, budget=_budget(args.budget_gib))
    fit = report["fit"]
    print(f"backend {report['backend']}")
    if "loader" in report:
        print(f"loader {report['loader']} lecore {report['lecore']} bits {report['bits']} group {report['group_size']}")
        print(f"histogram {report['histogram']}")
    if "strategy" in report:
        print(f"strategy {report['strategy']}")
    print(f"fit {fit.level}")
    for message in fit.messages:
        print(message)
    return 0 if fit.level != "refuse" else 1


def _generate(args):
    if args.backend is None:
        name, backend = select_backend(args.model)
    else:
        name, backend = args.backend, get("mps" if args.backend == "cpu" else args.backend)
    print(f"backend {name}", file=sys.stderr)
    budget = M3_PRO_BYTES
    if name == "mlx":
        if not args.prompt:
            raise UnsupportedDtype("mlx generate needs --prompt")
        loaded = backend.load(
            args.model, trust_repo_code=args.trust_repo_code, context=args.context, budget=budget,
        )
        result = backend.generate(loaded, args.prompt, max_tokens=args.max_tokens, context=args.context)
        print(result["text"])
        return 0
    if not args.tokens:
        raise UnsupportedDtype("mps generate needs --tokens; text prompts go through --backend mlx")
    ids = [int(part) for part in args.tokens.split(",") if part != ""]
    device = args.device or ("cpu" if name == "cpu" else None)
    loaded = backend.load(args.model, device=device, context=args.context, budget=budget)
    try:
        result = backend.generate(loaded, ids, max_tokens=args.max_tokens)
    finally:
        loaded.close()
    print(",".join(str(token) for token in result["token_ids"]))
    return 0
