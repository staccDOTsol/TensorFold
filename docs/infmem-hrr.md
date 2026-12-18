# infmem / HRR status and the DS4.1 Strix fit

Verdict: **partial**. A pretrained model converted to HRR attention has not recalled a
passkey in any card checked here. A from-scratch gated HRR model can train. The
DeepSeek needle that worked was a retrieval spill with attention left unchanged.
`--kv infmem` and `--kv hrr` are opt-in budget names. They do not replace the
served cache. The fit below uses the KV layouts already in
`zig/src/families/deepseek_v41/kv/layout.zig`.

## What was checked

| Source | What it is | Result |
| --- | --- | --- |
| `staccs/Qwen2.5-0.5B-lecore-infmem` README and `hrr_swa.py` | Constant-memory Qwen2.5-0.5B. The shipping checkpoint is `MEM=delta2`, a gated delta rule. `MEM=hrr` is the previous branch. | HRR passkey 0/12 at 1K, 4K and 8K. Delta2 single passkey 12/12 through 32K. Multi-fact `hardeval` 11/108 against 95/108 for the original model. Decode state 8,945,664 bytes. |
| `staccs/holo-llm-hrr-attention` `POSTMORTEM.md` | From-scratch vs conversion. | From-scratch 12M enwik8: softmax 1.754 bits/byte, gated HRR 2.007. Five conversion attempts on Qwen 0.5B, 1.5B and 72B failed (2 of 80 layers already 6.8× perplexity). Long-stream unbind at 1M, 10M and 200M steps was noise, including with decay off. |
| Same repo `RESULTS.md` | leCore bind `irfft(rfft(a)*rfft(b))`. | Unitary atoms unbind at T=1 with cosine 1. Gated HRR beat softmax on that byte corpus at T=2048 when `a_init` was 0.9. Uniform HRR did not. |
| `staccs/Qwen3-32B-lecore-hrr` README | Gates on Qwen3-32B, base weights untouched. | The card says passkey recall still fails. Constant state on the small proof is 3.3 MB. |
| `staccs/lecore-hrr-gpt2` README | GPT-2 HRR code and small checkpoints. | The status line says passkey recall fails. The BPC tables are a different claim (from-scratch language modeling). `POSTMORTEM.md` says the 303M and 709M checkpoints were not recovered. |
| `staccs/lecore-deepseek-v4-flash-hrr` card | Gateway in front of stock Flash. | Attention unmodified. Retrieval is Okapi BM25. The VSA/HRR arm is described as the dead fallback. One 98k needle spilled to about 2090 GPU tokens and was recalled. |
| `tools/fleet/hrr_synthetic.py` on this machine | NumPy, dim 512, seed 0, no checkpoint. | Unitary T=1 cosine 1.000000. Gaussian T=1 cosine 0.7377. Bundle of 64 cosine 0.2056. Bundle of 4096 cosine 0.0400. |

`staccDOTsol/leCore` and `staccDOTsol/supercontext` measure the same split: the
lexical ranker is the one that scores, and adding the dense VSA arm made SciFact
nDCG worse. `holographic_kvcompress.py` is a separate low-rank KV fit with a
self-test; it was not run here because it needs a Qwen layer activation, and it
is lossy. It is not wired into the server.

## What `--kv` does

`tensorfold serve --kv` accepts `exact` (the default), `fp8`, `q8`, `q4`,
`window`, `spill`, `infmem` and `hrr`. The value is stored on the serve args and
advertised with the other flags. No value changes the live KV kernel. `infmem`
and `hrr` are marked experimental and are excluded from the fit. An unknown
value is refused by name.

`q8` on this family is the served fp8 row. The checkpoint already stores
compressed KV as fp8 (584-byte comp row plus an 8-byte scale) and the index as
fp8 (132 bytes). `q4` is the layout's fp4 comp row (384 bytes) with the same
index. This tree prices that row; this change does not switch a server onto it.

## DS4.1 on a 107.87 GiB Strix Halo pool

Weights are the card's 103.43 GB file, 103,430,000,000 bytes (96.33 GiB). The
card also prints 96.32 GiB. The pool is 107.87 GiB, 115,824,530,555 bytes.
Residual after weights: 11.54 GiB. The card's 115 GiB minimum is 7.13 GiB above
the pool, so the published floor does not fit.

Bytes per token are the release families in `kv/layout.zig`: KV sources at
layers 2, 8, 14 (ratio 2) and 20 (ratio 1).

| Mode | Bytes/token | Tokens priced | KV | Weights + KV | Fits 107.87 GiB | Useful (≥32K) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| exact, fp8, q8 | 1790 | 1,048,576 | 1.75 GiB | 98.07 GiB | yes | yes |
| q4 | 1290 | 1,048,576 | 1.26 GiB | 97.59 GiB | yes | yes |
| window | 1790 | 128 | 0.21 MiB | 96.33 GiB | yes | no |
| spill | 1790 | 2090 | 3.6 MiB | 96.33 GiB | yes | no |
| infmem, hrr | — | — | not applied | — | no | no |

q4 saves 0.49 GiB at the native 1,048,576-token window. That does not close the
7.13 GiB gap under the 115 GiB floor. After a 1M fp8 cache, 9.80 GiB remains for
activations and runtime. That working set was not measured here. Engram n-gram
tables (about 203 GiB on the card) are not in the 103.43 GB file and do not fit
the pool.

The numbers are locked by `zig/src/server/kv_budget.zig`.
