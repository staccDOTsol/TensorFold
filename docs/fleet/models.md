# QwenCoin fleet model index

One row per model repo under [huggingface.co/staccs](https://huggingface.co/staccs), from the fleet index of 2026-12-16 plus each repo's file list and config. Every repo's README carries the same facts in a top and bottom bookend.

- Fit columns are for the smallest weight set in the repo, plus an fp16 KV estimate at 8,192 tokens where a config gives one. Budgets are tier size minus 2 GiB for 24 GB and 36 GB, and the measured 107.87 GiB HIP pool for the 128 GB Strix Halo.
- Circuits mode is read from each repo's `qwencoin-circuits.json`. No repo has one yet, so every row is `pending bake`.
- Sizes are GiB.

| Model | Base | Abliterated | Quant types | Smallest GiB | Fits 24 / 36 / 128 GB | Circuits mode |
|---|---|---|---|---:|---|---|
| [`Apertus-70B-Instruct-2509-lecore-hrr`](https://huggingface.co/staccs/Apertus-70B-Instruct-2509-lecore-hrr) | swiss-ai/Apertus-70B-Instruct-2509 | no | none | - | n/a | pending bake |
| [`cadence-9b-Qwencoin`](https://huggingface.co/staccs/cadence-9b-Qwencoin) | abhisheke203/cadence-9b | no | safetensors | 16.68 | yes / yes / yes | pending bake |
| [`caveling-2-mini-Qwencoin`](https://huggingface.co/staccs/caveling-2-mini-Qwencoin) | caveman-so/caveling-2-mini | no | safetensors | 18.78 | yes / yes / yes | pending bake |
| [`cellgemma-e4b-Qwencoin`](https://huggingface.co/staccs/cellgemma-e4b-Qwencoin) | google/cellgemma-e4b | no | safetensors | 14.40 | yes / yes / yes | pending bake |
| [`Cyber-Frost-35B-Qwencoin`](https://huggingface.co/staccs/Cyber-Frost-35B-Qwencoin) | Blackfrost-AI/Cyber-Frost-35B | no | safetensors | 106.58 | no / no / yes | pending bake |
| [`DeepSeek-R1-Distill-Llama-70B-lecore-GGUF`](https://huggingface.co/staccs/DeepSeek-R1-Distill-Llama-70B-lecore-GGUF) | deepseek-ai/DeepSeek-R1-Distill-Llama-70B | no | lecore-mix, Q4_K_M | 25.33 | no / yes / yes | pending bake |
| [`DeepSeek-R1-Distill-Llama-70B-lecore-mlx`](https://huggingface.co/staccs/DeepSeek-R1-Distill-Llama-70B-lecore-mlx) | deepseek-ai/DeepSeek-R1-Distill-Llama-70B | no | safetensors | 24.94 | no / yes / yes | pending bake |
| [`DeepSeek-V3.1-Qwencoin`](https://huggingface.co/staccs/DeepSeek-V3.1-Qwencoin) | deepseek-ai/DeepSeek-V3.1 | no | safetensors | 641.30 | no / no / no | pending bake |
| [`DeepSeek-V4.1-Flash-1017-abliterated-dealignai-lecore-vq11cal-GGUF`](https://huggingface.co/staccs/DeepSeek-V4.1-Flash-1017-abliterated-dealignai-lecore-vq11cal-GGUF) | dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8 | yes | lecore-vq11cal | 96.32 | no / no / yes | pending bake |
| [`DeepSeek-V4.1-Flash-1017-abliterated-mrfakename-lecore-vq11cal-GGUF`](https://huggingface.co/staccs/DeepSeek-V4.1-Flash-1017-abliterated-mrfakename-lecore-vq11cal-GGUF) | mrfakename/DeepSeek-V4.1-Flash-1017-abliterated | yes | lecore-vq11cal | 96.32 | no / no / yes | pending bake |
| [`DeepSeek-V4.1-Flash-1017-abliterated-pqhaz-lecore-vq11cal-GGUF`](https://huggingface.co/staccs/DeepSeek-V4.1-Flash-1017-abliterated-pqhaz-lecore-vq11cal-GGUF) | pqhaz/DeepSeek-V4.1-Flash-1017-heretic | yes | lecore-vq11cal | 96.32 | no / no / yes | pending bake |
| [`DeepSeek-V4.1-Flash-1017-abliterated-rumplestilzken-lecore-vq11cal-GGUF`](https://huggingface.co/staccs/DeepSeek-V4.1-Flash-1017-abliterated-rumplestilzken-lecore-vq11cal-GGUF) | rumplestilzken/DeepSeek-V4.1-Flash-1017-abliterated | yes | lecore-vq11cal | 96.32 | no / no / yes | pending bake |
| [`DeepSeek-V4.1-Flash-1017-lecore-vq10sh12-GGUF`](https://huggingface.co/staccs/DeepSeek-V4.1-Flash-1017-lecore-vq10sh12-GGUF) | deepseek-ai/DeepSeek-V4.1-Flash-1017 | no | lecore-vq10sh12 | 92.31 | no / no / yes | pending bake |
| [`Ergo-bf16-Qwencoin`](https://huggingface.co/staccs/Ergo-bf16-Qwencoin) | Amazon-FMR/Ergo-bf16 | no | safetensors | 2063.57 | no / no / no | pending bake |
| [`Ergo-dspark-Qwencoin`](https://huggingface.co/staccs/Ergo-dspark-Qwencoin) | Amazon-FMR/Ergo-dspark | no | safetensors | 6.03 | yes / yes / yes | pending bake |
| [`Ergo-mxfp8-Qwencoin`](https://huggingface.co/staccs/Ergo-mxfp8-Qwencoin) | Amazon-FMR/Ergo-mxfp8 | no | safetensors | 1087.07 | no / no / no | pending bake |
| [`Ergo-Qwencoin`](https://huggingface.co/staccs/Ergo-Qwencoin) | Amazon-FMR/Ergo | no | safetensors | 583.07 | no / no / no | pending bake |
| [`Ergo-Uncensored-Qwencoin`](https://huggingface.co/staccs/Ergo-Uncensored-Qwencoin) | OpenUncensored/Ergo-Uncensored | yes | safetensors | 583.07 | no / no / no | pending bake |
| [`flint-v1.1-Qwencoin`](https://huggingface.co/staccs/flint-v1.1-Qwencoin) | RecursiveSI/flint-v1.1 | no | safetensors | 74.11 | no / no / yes | pending bake |
| [`flung-8b-Qwencoin`](https://huggingface.co/staccs/flung-8b-Qwencoin) | black-forest-labs/flung-8b | no | safetensors | 16.82 | yes / yes / yes | pending bake |
| [`gemma-3-27b-it-lecore-GGUF`](https://huggingface.co/staccs/gemma-3-27b-it-lecore-GGUF) | google/gemma-3-27b-it | no | lecore-mix, Q4_K_M | 10.88 | yes / yes / yes | pending bake |
| [`gemma-3-27b-it-lecore-mlx`](https://huggingface.co/staccs/gemma-3-27b-it-lecore-mlx) | google/gemma-3-27b-it | no | safetensors | 10.98 | yes / yes / yes | pending bake |
| [`GLM-5.3-Flash-Qwencoin`](https://huggingface.co/staccs/GLM-5.3-Flash-Qwencoin) | zai-org/GLM-5.3-Flash | no | safetensors | 305.79 | no / no / no | pending bake |
| [`gpt-oss-120b-Qwencoin`](https://huggingface.co/staccs/gpt-oss-120b-Qwencoin) | openai/gpt-oss-120b | no | safetensors | 121.54 | no / no / no | pending bake |
| [`granite-docling-v2-2b-Qwencoin`](https://huggingface.co/staccs/granite-docling-v2-2b-Qwencoin) | ibm-granite/granite-docling-v2-2b | no | safetensors | 5.00 | yes / yes / yes | pending bake |
| [`holo-llm-hrr-attention`](https://huggingface.co/staccs/holo-llm-hrr-attention) | unknown | no | none | - | n/a | pending bake |
| [`inkling-2-mini-iq4nl-qwork-v2`](https://huggingface.co/staccs/inkling-2-mini-iq4nl-qwork-v2) | thinkingmachines/Inkling-2-Mini | no | IQ4_NL | 16.42 | yes / yes / yes | pending bake |
| [`inkling-2-mini-q8-qwork-v2`](https://huggingface.co/staccs/inkling-2-mini-q8-qwork-v2) | thinkingmachines/Inkling-2-Mini | no | Q8_0 | 25.91 | no / yes / yes | pending bake |
| [`Inkling-2-Mini-QWork-IQ4`](https://huggingface.co/staccs/Inkling-2-Mini-QWork-IQ4) | thinkingmachines/Inkling-2-Mini | no | IQ4_NL | 16.42 | yes / yes / yes | pending bake |
| [`Inkling-2-Mini-QWork-Q8`](https://huggingface.co/staccs/Inkling-2-Mini-QWork-Q8) | thinkingmachines/Inkling-2-Mini | no | Q8_0 | 25.91 | no / yes / yes | pending bake |
| [`lecore-303m-rerun`](https://huggingface.co/staccs/lecore-303m-rerun) | unknown | no | none | - | n/a | pending bake |
| [`lecore-bge-assimilated`](https://huggingface.co/staccs/lecore-bge-assimilated) | BAAI/bge-base-en-v1.5 | no | safetensors | 0.41 | yes / yes / yes | pending bake |
| [`lecore-deepseek-v4-flash-hrr`](https://huggingface.co/staccs/lecore-deepseek-v4-flash-hrr) | deepseek-ai/DeepSeek-V4-Flash-0731 | no | safetensors | 0.99 | yes / yes / yes | pending bake |
| [`lecore-hrr-gpt2`](https://huggingface.co/staccs/lecore-hrr-gpt2) | unknown | no | none | - | n/a | pending bake |
| [`lecore-qwen35-9b-assimilated`](https://huggingface.co/staccs/lecore-qwen35-9b-assimilated) | Qwen/Qwen3.5-9B | no | safetensors | 17.98 | yes / yes / yes | pending bake |
| [`Llama-3.3-70B-Instruct-lecore-GGUF`](https://huggingface.co/staccs/Llama-3.3-70B-Instruct-lecore-GGUF) | meta-llama/Llama-3.3-70B-Instruct | no | lecore-mix, Q4_K_M | 25.33 | no / yes / yes | pending bake |
| [`Llama-3.3-70B-Instruct-lecore-hrr`](https://huggingface.co/staccs/Llama-3.3-70B-Instruct-lecore-hrr) | meta-llama/Llama-3.3-70B-Instruct | no | none | - | n/a | pending bake |
| [`Llama-3.3-70B-Instruct-lecore-mlx`](https://huggingface.co/staccs/Llama-3.3-70B-Instruct-lecore-mlx) | meta-llama/Llama-3.3-70B-Instruct | no | safetensors | 24.95 | no / yes / yes | pending bake |
| [`Llama-3_3-Nemotron-Super-49B-v1_5-lecore-GGUF`](https://huggingface.co/staccs/Llama-3_3-Nemotron-Super-49B-v1_5-lecore-GGUF) | nvidia/Llama-3_3-Nemotron-Super-49B-v1_5 | no | lecore-mix, Q4_K_M | 18.37 | yes / yes / yes | pending bake |
| [`Llama-3_3-Nemotron-Super-49B-v1_5-lecore-hrr`](https://huggingface.co/staccs/Llama-3_3-Nemotron-Super-49B-v1_5-lecore-hrr) | nvidia/Llama-3_3-Nemotron-Super-49B-v1_5 | no | none | - | n/a | pending bake |
| [`Llama-3_3-Nemotron-Super-49B-v1_5-lecore-mlx`](https://huggingface.co/staccs/Llama-3_3-Nemotron-Super-49B-v1_5-lecore-mlx) | nvidia/Llama-3_3-Nemotron-Super-49B-v1_5 | no | safetensors | 18.16 | yes / yes / yes | pending bake |
| [`Loyal-6GB-Qwencoin-GGUF`](https://huggingface.co/staccs/Loyal-6GB-Qwencoin-GGUF) | LoyalAI/loyal-6gb | no | TQ1_0 | 5.74 | yes / yes / yes | pending bake |
| [`Lumine2-Qwencoin`](https://huggingface.co/staccs/Lumine2-Qwencoin) | LumineResearch/Lumine2 | no | safetensors | 17.98 | yes / yes / yes | pending bake |
| [`MiniCPM5-15B-A2.5B-Qwencoin`](https://huggingface.co/staccs/MiniCPM5-15B-A2.5B-Qwencoin) | openbmb/MiniCPM5-15B-A2.5B | no | safetensors | 27.95 | no / yes / yes | pending bake |
| [`Muse-Glimmer-30B-lecore-GGUF`](https://huggingface.co/staccs/Muse-Glimmer-30B-lecore-GGUF) | meta-models/Muse-Glimmer-30B | no | lecore-mix, Q4_K_M | 14.76 | yes / yes / yes | pending bake |
| [`Muse-Glimmer-30B-lecore-mlx`](https://huggingface.co/staccs/Muse-Glimmer-30B-lecore-mlx) | meta-models/Muse-Glimmer-30B | no | safetensors | 14.91 | yes / yes / yes | pending bake |
| [`Muse-Spark-Open-816B-A42B-lecore-mlx`](https://huggingface.co/staccs/Muse-Spark-Open-816B-A42B-lecore-mlx) | meta-models/Muse-Spark-Open-816B-A42B | no | safetensors | 242.39 | no / no / no | pending bake |
| [`PaddleOCR-VL-1.8-Qwencoin`](https://huggingface.co/staccs/PaddleOCR-VL-1.8-Qwencoin) | PaddlePaddle/PaddleOCR-VL-1.8 | no | safetensors | 1.79 | yes / yes / yes | pending bake |
| [`prelude-base-Qwencoin`](https://huggingface.co/staccs/prelude-base-Qwencoin) | openeurollm/prelude-base | no | safetensors | 16.94 | yes / yes / yes | pending bake |
| [`Qwen2.5-0.5B-lecore-infmem`](https://huggingface.co/staccs/Qwen2.5-0.5B-lecore-infmem) | Qwen/Qwen2.5-0.5B | no | none | - | n/a | pending bake |
| [`Qwen2.5-72B-Instruct-lecore-GGUF`](https://huggingface.co/staccs/Qwen2.5-72B-Instruct-lecore-GGUF) | Qwen/Qwen2.5-72B-Instruct | no | lecore-mix, Q4_K_M | 28.87 | no / yes / yes | pending bake |
| [`Qwen2.5-72B-Instruct-lecore-hrr`](https://huggingface.co/staccs/Qwen2.5-72B-Instruct-lecore-hrr) | Qwen/Qwen2.5-72B-Instruct | no | none | - | n/a | pending bake |
| [`Qwen2.5-72B-Instruct-lecore-mlx`](https://huggingface.co/staccs/Qwen2.5-72B-Instruct-lecore-mlx) | Qwen/Qwen2.5-72B-Instruct | no | safetensors | 24.96 | no / yes / yes | pending bake |
| [`Qwen3-32B-lecore-19g-GGUF`](https://huggingface.co/staccs/Qwen3-32B-lecore-19g-GGUF) | Qwen/Qwen3-32B | no | lecore-mix, Q4_K_M | 17.36 | yes / yes / yes | pending bake |
| [`Qwen3-32B-lecore-19g-mlx`](https://huggingface.co/staccs/Qwen3-32B-lecore-19g-mlx) | Qwen/Qwen3-32B | no | safetensors | 17.35 | yes / yes / yes | pending bake |
| [`Qwen3-32B-lecore-GGUF`](https://huggingface.co/staccs/Qwen3-32B-lecore-GGUF) | Qwen/Qwen3-32B | no | lecore-mix, Q4_K_M | 12.22 | yes / yes / yes | pending bake |
| [`Qwen3-32B-lecore-hrr`](https://huggingface.co/staccs/Qwen3-32B-lecore-hrr) | Qwen/Qwen3-32B | no | none | - | n/a | pending bake |
| [`Qwen3-32B-lecore-mlx`](https://huggingface.co/staccs/Qwen3-32B-lecore-mlx) | Qwen/Qwen3-32B | no | safetensors | 12.10 | yes / yes / yes | pending bake |
| [`Qwen3-4B-Instruct-2507-Leanify`](https://huggingface.co/staccs/Qwen3-4B-Instruct-2507-Leanify) | Qwen/Qwen3-4B-Instruct-2507 | no | safetensors | 7.49 | yes / yes / yes | pending bake |
| [`Qwen3-4B-Instruct-2507-Qwencoin`](https://huggingface.co/staccs/Qwen3-4B-Instruct-2507-Qwencoin) | Qwen/Qwen3-4B-Instruct-2507 | no | Q4_K_M | 2.33 | yes / yes / yes | pending bake |
| [`Qwen3-Coder-30B-A3B-Instruct-Qwencoin`](https://huggingface.co/staccs/Qwen3-Coder-30B-A3B-Instruct-Qwencoin) | Qwen/Qwen3-Coder-30B-A3B-Instruct | no | safetensors | 56.87 | no / no / yes | pending bake |
| [`Qwen3.5-0.8B-lecore-assimilated`](https://huggingface.co/staccs/Qwen3.5-0.8B-lecore-assimilated) | Qwen/Qwen3.5-0.8B | no | safetensors | 1.63 | yes / yes / yes | pending bake |
| [`Qwen3.5-0.8B-qwencoin`](https://huggingface.co/staccs/Qwen3.5-0.8B-qwencoin) | Qwen/Qwen3.5-0.8B | no | safetensors | 4.05 | yes / yes / yes | pending bake |
| [`Qwen3.5-2B-qwencoin`](https://huggingface.co/staccs/Qwen3.5-2B-qwencoin) | Qwen/Qwen3.5-2B | no | safetensors | 7.40 | yes / yes / yes | pending bake |
| [`Qwen3.5-397B-A17B-FP8-Qwencoin`](https://huggingface.co/staccs/Qwen3.5-397B-A17B-FP8-Qwencoin) | Qwen/Qwen3.5-397B-A17B-FP8 | no | safetensors | 378.26 | no / no / no | pending bake |
| [`Qwen3.5-4B-qwencoin`](https://huggingface.co/staccs/Qwen3.5-4B-qwencoin) | Qwen/Qwen3.5-4B | no | safetensors | 14.27 | yes / yes / yes | pending bake |
| [`Qwen3.5-9B-Ablit-Qwencoin-GGUF`](https://huggingface.co/staccs/Qwen3.5-9B-Ablit-Qwencoin-GGUF) | DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF | yes | IQ4_NL, Q4_K_M, Q6_K, Q8_0 | 6.29 | yes / yes / yes | pending bake |
| [`Qwen3.5-9B-Qwencoin`](https://huggingface.co/staccs/Qwen3.5-9B-Qwencoin) | Qwen/Qwen3.5-9B | no | Q4_K_M | 5.38 | yes / yes / yes | pending bake |
| [`Qwen3.6-35B-A3B-Qwencoin`](https://huggingface.co/staccs/Qwen3.6-35B-A3B-Qwencoin) | Qwen/Qwen3.6-35B-A3B | no | safetensors | 66.97 | no / no / yes | pending bake |
| [`Qwen3.8-27B-Ablit-Qwencoin-GGUF`](https://huggingface.co/staccs/Qwen3.8-27B-Ablit-Qwencoin-GGUF) | huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF | yes | TQ1_0 | 6.16 | yes / yes / yes | pending bake |
| [`Qwen3.8-27B-lecore-GGUF`](https://huggingface.co/staccs/Qwen3.8-27B-lecore-GGUF) | Qwen/Qwen3.8-27B | no | lecore-mix, Q4_K_M | 14.41 | yes / yes / yes | pending bake |
| [`Qwen3.8-27B-lecore-mlx`](https://huggingface.co/staccs/Qwen3.8-27B-lecore-mlx) | Qwen/Qwen3.8-27B | no | safetensors | 14.39 | yes / yes / yes | pending bake |
| [`Qwen3.8-27B-Qwencoin`](https://huggingface.co/staccs/Qwen3.8-27B-Qwencoin) | Qwen/Qwen3.8-27B | no | safetensors | 51.75 | no / no / yes | pending bake |
| [`Qwen4-35B-A3B-abliterated-UD-GGUF-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-abliterated-UD-GGUF-Qwencoin) | SC117/Qwen4-35B-A3B-abliterated-UD-GGUF | yes | UD-IQ2_XS, UD-Q2_K_XL, UD-Q3_K_XL, UD-IQ4_XS, UD-Q4_K_M, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q8_K_XL | 22.79 | no / yes / yes | pending bake |
| [`Qwen4-35B-A3B-ATX-10GB-3.1bpw-GGUF-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-ATX-10GB-3.1bpw-GGUF-Qwencoin) | Qwen/Qwen4-35B-A3B | no | ATX-3.1bpw | 12.99 | yes / yes / yes | pending bake |
| [`Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-ATX-12GB-3.5bpw-GGUF-Qwencoin) | Qwen/Qwen4-35B-A3B | no | ATX-3.5bpw | 14.44 | yes / yes / yes | pending bake |
| [`Qwen4-35B-A3B-Dflash2-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-Dflash2-Qwencoin) | RadixArk/Qwen4-35B-A3B-Dflash2 | no | safetensors | 0.74 | yes / yes / yes | pending bake |
| [`Qwen4-35B-A3B-FP8-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-FP8-Qwencoin) | Qwen/Qwen4-35B-A3B-FP8 | no | safetensors | 56.03 | no / no / yes | pending bake |
| [`Qwen4-35B-A3B-MLX-3bit-SSD-PLE-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-MLX-3bit-SSD-PLE-Qwencoin) | Qwen/Qwen4-35B-A3B | no | safetensors | 17.39 | yes / yes / yes | pending bake |
| [`Qwen4-35B-A3B-OBLITERATED-GGUF-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-OBLITERATED-GGUF-Qwencoin) | OBLITERATUS/Qwen4-35B-A3B-OBLITERATED | yes | Q4_K_M | 30.64 | no / yes / yes | pending bake |
| [`Qwen4-35B-A3B-OBLITERATED-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-OBLITERATED-Qwencoin) | OBLITERATUS/Qwen4-35B-A3B-OBLITERATED | yes | Q4_K_M, Q8_0 | 33.08 | no / yes / yes | pending bake |
| [`Qwen4-35B-A3B-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-Qwencoin) | Qwen/Qwen4-35B-A3B | no | safetensors | 105.84 | no / no / yes | pending bake |
| [`Qwen4-35B-A3B-UD-Q4_K_XL-abliterated-GGUF-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-UD-Q4_K_XL-abliterated-GGUF-Qwencoin) | unsloth/Qwen4-35B-A3B-GGUF (ablit source OpenUncensored per card links) | yes | UD-Q4_K_XL | 57.04 | no / no / yes | pending bake |
| [`Qwen4-35B-A3B-Uncensored-GGUF-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-Uncensored-GGUF-Qwencoin) | Qwen/Qwen4-35B-A3B (AtomicChat uncensored) | yes | IQ2_XXS, IQ2_XS, IQ3_S, IQ4_XS, Q4_K_M, Q5_K_M, Q6_K, Q8_0 | 21.55 | yes / yes / yes | pending bake |
| [`Qwen4-35B-A3B-Uncensored-Qwencoin`](https://huggingface.co/staccs/Qwen4-35B-A3B-Uncensored-Qwencoin) | OpenUncensored/Qwen4-35B-A3B-Uncensored | yes | safetensors | 105.84 | no / no / yes | pending bake |
| [`QwQ-32B-lecore-GGUF`](https://huggingface.co/staccs/QwQ-32B-lecore-GGUF) | Qwen/QwQ-32B | no | lecore-mix, Q4_K_M | 12.21 | yes / yes / yes | pending bake |
| [`QwQ-32B-lecore-hrr`](https://huggingface.co/staccs/QwQ-32B-lecore-hrr) | Qwen/QwQ-32B | no | none | - | n/a | pending bake |
| [`QwQ-32B-lecore-mlx`](https://huggingface.co/staccs/QwQ-32B-lecore-mlx) | Qwen/QwQ-32B | no | safetensors | 12.10 | yes / yes / yes | pending bake |
| [`Seed-OSS-36B-Instruct-lecore-mlx`](https://huggingface.co/staccs/Seed-OSS-36B-Instruct-lecore-mlx) | ByteDance-Seed/Seed-OSS-36B-Instruct | no | safetensors | 17.68 | yes / yes / yes | pending bake |
| [`Tenet-Qwen4-35B-A3B-Abliterated-Unslop-v3-GGUF-Qwencoin`](https://huggingface.co/staccs/Tenet-Qwen4-35B-A3B-Abliterated-Unslop-v3-GGUF-Qwencoin) | Qwen/Qwen4-35B-A3B via mr-andrey-isachenko/Tenet-…-Abliterated-Unslop-v3 | yes | IQ3_M, IQ4_XS, Q4_K_M, Q5_K_M, Q6_K, Q8_0 | 27.04 | no / yes / yes | pending bake |
| [`Unlimited-SVG-Qwencoin`](https://huggingface.co/staccs/Unlimited-SVG-Qwencoin) | baidu/Unlimited-SVG | no | safetensors | 6.21 | yes / yes / yes | pending bake |
