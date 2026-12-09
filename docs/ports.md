# Serial ports

Four ports share one reserved token range. Each port is a byte stream. The KV
cache remains the model's RAM. A circuit opcode is the instruction. Each run
appends a trace, and SHA-256 of that trace is the digest qwork can cover.

This is the host router in `zig/src/server/ports.zig`. It does not mine, and it
does not insert the range into a shipped vocabulary. A checkpoint whose
tokenizer already uses ids at or above 2,000,000 must not enable the range.

## Token range

`port_base` is 2,000,000. Port `p` byte `b` is `port_base + p * 256 + b`.

| Port | Role | First id | Last id |
| --- | --- | ---: | ---: |
| 0 | user | 2000000 | 2000255 |
| 1 | tools | 2000256 | 2000511 |
| 2 | peer models | 2000512 | 2000767 |
| 3 | chain | 2000768 | 2001023 |

Circuit opcodes occupy the next 256 ids, starting at 2,001,024. Opcode 1 is
identity. Opcode 2 replaces the addressed port with SHA-256 of its bytes.
Any other opcode is refused.

The added-token spelling for port `p` byte `b` is `<|p{p}_{b}|>`, with the byte
in two lowercase hex digits. `addedTokenName` builds that spelling. The chat
fragment in `template_fragment` maps roles `user`, `tool`/`tools`, `peer` and
`chain` onto ports 0–3.

## Router

`encode` writes a byte string as port tokens. `Router.feed` appends those bytes
to the matching stream and runs a circuit token against port 3. `qworkHash`
is SHA-256 over each trace header (opcode, port, input length, output length)
and the circuit output bytes. The same tokens hash to the same digest. A
difficulty loop is not implemented: the digest is the proof material, not a
search.

Peer traffic is port 2. Chain traffic is port 3. The streams do not share
bytes unless a circuit copies them.

## In weight, or the side file, per checkpoint

The route is the checkpoint file `qwencoin-circuits.json`. TensorFold does not
infer it from the family name. The bake writes `kept` (`in_weight` or
`sidecar`), `reason`, and `base_ok` after the circuit matches its reference
and the base outputs stay inside tolerance. `circuit_manifest.zig` reads that
record. A missing file, `base_ok: false`, or a digest that does not match
hashlib selects the sidecar.

`in_weight` means the circuit lives in the checkpoint's own layer tensors.
Five prepended MoE layers (eight forced experts plus the shared expert) are
that case, and only after 15 hashlib matches on CPU, HIP, and MLX with the
base files unchanged. A tensor file that sits next to the base weights and is
not those layers is `sidecar_native`. The separate
`model-qwencoin-circuits.safetensors` file remains the `sidecar`. `info`
prints `circuits: <mode> (<reason>)`.

`qworkHash` covers the trace and the mode that ran. A difficulty search is not
implemented. `circuit_sha.forward` runs the baked int16 SHA-256 on CPU, HIP
and MLX when port 1 or port 3 has bytes, and that digest is the hashlib
digest. `tools/fleet/bake_sha256.py` writes the tensors and the manifest.
Sizing for Ed25519 in both modes is `docs/circuits/ed25519.md`.
