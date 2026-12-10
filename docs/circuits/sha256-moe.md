# SHA-256 on a Qwen4-style MoE checkpoint

`hashformer/merge.py` does not widen this model. It reads `intermediate_size`
(around lines 236–241), hard-codes `Qwen3_5ForCausalLM` (around 248–250), and
copies MoE, router, shared-expert, hyper-connection, per-layer, and indexer
tensors without widening them (around 434–453).

The measured Qwen4-35B-A3B shape is 40 MoE layers, 256 experts, top-8, each
expert 512 wide, plus one 512-wide gated shared expert. The router tensor has
no bias. There are 30 DeltaNet layers and 10 full-attention layers, 4-stream
hyper-connections (8192-wide residual), and per-layer n-gram embeddings. The
SHA-256 chip wants 1,473 SwiGLU units. The slot this bake uses is five layers
run before the language stack, with eight forced experts (equal logits, so
each takes 1/8) plus the shared expert: 4,608 units.

`tools/fleet/bake_sha256.py` writes those layers as `model.layers.{0..4}.mlp.experts.{0..7}.sha256`
plus the shared expert, in `circuit-layers.bin`. It sets `kept` to `in_weight`
only when 15 inputs match hashlib on the CPU, HIP, and MLX entry points and
the checkpoint's existing files are byte-for-byte unchanged. Otherwise the
manifest says `sidecar`. A file of constants that is not inside those layer
tensors is `sidecar_native`, not `in_weight`.

Circuit values are f32 pairs of the 16-bit halves, so the constants are exact.
The forward refuses an f16 accumulation and a q8_1 activation: either one
breaks the 2^40 RMSNorm ballast. Base Q4_K bytes are not rewritten.

Not verified on a device or on the 35B weights: a hyper-connection that passes
the ballast through unchanged, the sparse indexer, per-layer embeddings staying
off the circuit dims, and that the router is softmax. HIP and MLX here run the
same f32 rounds as the CPU. They are not separate GPU kernels.

QWork is attempted for every checkpoint and kept as `sidecar`. Its 264M int16
weights are exact in bf16 and fp16, and exact with fp32 accumulation (max row
sum 302,002, under 2^24). fp16 accumulation and Q-types break that. The sign
step and the xoshiro expansion have no circuit pieces, so there is nothing
exact to merge yet.
