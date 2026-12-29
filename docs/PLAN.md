[**English**](PLAN.md) | [Русский](PLAN.ru.md)

# ZeusLLM — plan and status

Hardware: single RTX 3090 24 GiB (sm_86), CUDA 12.x, 12 CPU, 60 GiB RAM.

## Completed

- **M0 — foundation**: GGUF reader (mmap, shards, KV), BPE tokenizer, quant decoders, CTest suite, CLI utilities.
- **M1 — Qwen4-35B-A3B**: `qwen4exp` (40 layers: 30 GDN + 10 QSA, hyper-connections, PLE, MoE 256×top-8 + shared).
- **M2 — CUDA sm_86**: TMat Q8 GEMV/GEMM, dense dp4a, fp16 tensor-core GEMM, fused GDN/HC/PLE/QSA epilogues, grouped MoE prefill, batched verify, CUDA graphs.
- **M3 — speculative decoding**: DFlash2 drafter (`DF2P v1`, CUDA graph, selector lattice) + MTP fallback; p512 — ~300 tok/s (accept 89%).
- **M4 — full 1M context**: q8/q4 KV, q8 indexer pool → fp32, GPU cell selection without `mask[8192]`, KV streaming (pinned host RAM + resident slots + page_table resolve + staged prefill with prefetch), ring/adaptive buffers.
- **Stabilization**: tiled bitmap union over the actual context (opt-in shared up to 96 KB), block indexer scoring (shared tiles for 8 rows, 9 shuffles instead of 20), fp32 indexer pool, adaptive `pf_scores`/Tmax.

## Current results

See [`BENCHMARKS.md`](BENCHMARKS.md). Summary: p512 — ~300 tok/s (DFlash2 m5), p1400–p6500 — 5.0–5.2k tok/s prefill; 1M context with streaming: p6500 4.6k tok/s, p32k ~4.1k, p100k 3.3–3.5k, p300k ~2.1k prefill; decode 80–120 tok/s on long context.

## Next

- [ ] Speed up long-context prefill: tensor-core block scores / int8 pool shadow (currently `qsa_idxscore` is ~28% of chunk time at 100k), sparse attention optimization.
- [ ] Prefix cache/checkpoints for multi-turn conversations.
- [ ] HTTP server (OpenAI/Anthropic API) and request slots.
- [ ] Host-RAM experts / VRAM→RAM tiers for cards < 24 GiB.
- [ ] Other architectures (qwen35moe, etc.) and additional GPUs (sm_80/sm_89/sm_120).
