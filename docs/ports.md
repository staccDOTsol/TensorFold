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

## Side file, not a layer

The Qwencoin circuits that exist today are a side file,
`model-qwencoin-circuits.safetensors` (252 tensors, 529,619,912 bytes). A
Python bridge runs that file when the baked chat template makes a tool call.
Port 1 is the tool byte stream those calls use. The SHA-256 circuit in the
file is 164 tensors and 0.94 MiB: 15/15 match `hashlib` through
`ergo/runtime.py`, about 24 ms each, with a 120-byte input cap. QWork/1 is 72
int16 matrices and 504 MiB, sliced from `qwork.bin` (a Qwen3.5-0.8B MLP). The
aichat tables are 16 tensors and 123.5 KB.

`Router` in this tree hashes its own trace. It does not load that side file,
and it does not call into a model layer. The metadata label
`inkling_sha256_sparse` names the SHA-256 sparse format. It is not an Inkling
checkpoint. The Ed25519 sizing that follows the same side-file design is
`docs/circuits/ed25519.md`.
