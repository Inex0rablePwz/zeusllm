[**English**](BENCHMARKS.md) | [Русский](BENCHMARKS.ru.md)

# ZeusLLM — benchmarks

Bench: RTX 3090 24 GiB (sm_86), CUDA 12.x, 12 CPU, 60 GiB RAM, Linux.
Model: Qwen4-35B-A3B GSQ-RCO IQ3_XXS (`qwen4exp`, 40 layers + MTP `blk.40`), GGUF, 2 shards.
Greedy decoding; DFlash2 `--spec 32 --spec-m 5` unless stated otherwise.
Speed and accept depend on the prompt: repeated text gives lower accept (20–40%), regular text higher.

## Short and medium context (default `max_ctx=8192`)

| Prompt | Tokens | Prefill | Decode | Accept / notes |
| --- | ---: | ---: | ---: | --- |
| p512 | 560 | 3.75–3.85k tok/s (146–149 ms) | **295–301 tok/s** | 25/28 (89%), avg_keep 4.71; draft 2.4–2.5 ms, verify 13.3–13.4 ms |
| p1400 | 1610 | 5.0–5.2k tok/s (313–321 ms) | 261–279 tok/s | 25/28 (89%) |
| p3300 | 3500 | ~5.0–5.1k tok/s (685–708 ms) | 227–237 tok/s | accept 64–75% (varies per run) |
| p6500 | 7000 | ~5.0k tok/s (1388–1393 ms) | 219–227 tok/s | accept ~64–75% |
| short (9 tok) | 9 | 36–37 ms | 222–229 tok/s | auto MTP m=2 |

## Full 1M context (q8 KV streaming, `--max-ctx 1048576`)

Memory at 1M: pinned host RAM for KV **11.69 GiB**; free VRAM after `pf_init` **1.81–2.84 GiB**
(with DFlash2, resident slots 20480 blocks/layer = 0.96 GiB, one-layer staging 1.06 GiB).

| Prompt | Tokens | Prefill | Decode (spec m5) | Notes |
| --- | ---: | ---: | ---: | --- |
| p6500 | 7001 | **4.55–4.61k tok/s** (1.52–1.54 s) | 88–95 tok/s | verify 18.8–19.2 ms |
| p32k | 35005 | 4.08–4.19k tok/s (8.36–8.63 s) | 114–118 tok/s | ids = resident; verify 20.8–20.9 ms |
| p100k | 105015 | 3.24–3.56k tok/s (29.5–32.4 s) | 94–96 tok/s | ids bit-exact = resident; verify 21.4–21.8 ms |
| p300k | 315045 | ~2.06k tok/s (153 s) | ~79 tok/s | verify 25.7 ms |

Comparison against fully resident q8 (streaming validation): p6500 resident 4.74k vs stream 4.61k tok/s;
p32k resident 4.12k vs stream 4.08–4.19k; p100k resident 3.37k vs stream 3.24–3.56k tok/s.

## Long-context prefill profile

Last chunk of p100k (~103k context, T=2019), 1M stream, after indexer scoring optimization:

| Phase | Time | Share |
| --- | ---: | ---: |
| qsa_idxscore (indexer scoring) | 164.6 ms | 25% |
| qsa_attn (sparse QSA attention) | 144.5 ms | 22% |
| qsa_selrow (cell selection) | 24.6 ms | 4% |
| moe_exp + moe_rt + moe_shexp | 125.0 ms | 19% |
| GDN (qkv/conv/ssm/gnorm/out) | 113.9 ms | 17% |
| hyper-connections + PLE + head + projections | ~93 ms | 14% |
| **Chunk total** | **~669 ms** | 100% |

Before optimization `qsa_idxscore` took 278 ms (36% of the chunk) and p100k prefill was 3.24k tok/s;
after shared tiles (8 rows/block, 32-pool tiles) and 9-shuffle head reduction — 164.6 ms and 3.56k tok/s.

## Key optimizations

- **DFlash2**: activation prequantization (`tgemv_q8_pre`), attention v2 (one block per kv-head × 64-key chunk),
  R=ndraft+1 rows, draft-head over ndraft rows, CUDA graph of the block and `context_add` → p512 286 → 300 tok/s.
- **Prefill**: fused Q/K/V epilogue in QSA, fused GDN, fp16 de in MoE, TMat Q8, adaptive chunks and `pf_scores`.
- **Long context**: q8/q4 KV, KV streaming with resident slots and CLOCK resolve, staged prefill with H2D prefetch
  on `stream2_`, tiled bitmap union over actual context, block indexer scoring (9 shuffles instead of 20).
- **Memory**: qf weight copies only for `nextn.eh_proj` (−~2 GiB VRAM), GDN snapshots controlled by `ZEUS_SNAP_ROWS`,
  ring buffers (`idx_raw` 4096, `d_h_hist` 1024, fp16 KV mirror 4096), adaptive `pf_scores` budget up to 256 MiB.

## Muse Glimmer 1.5 30B (`zeus-glimmer`)

RTX 3090 24 GiB, target `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf`, DFlash `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`,
greedy, chat prompt 165 tokens (`--reasoning-effort low --current-date 2026-12-29`), answer 46 tokens.

| Mode | Prefill | Decode | Details |
| --- | ---: | ---: | --- |
| Target only | 1.14k p165 / 1.33k p512 tok/s | ~28 tok/s | INT8 IMMA/dp4a, Q5G32 weights, M128 prefill tiles |
| DFlash | 1.14k p165 / 1.33k p512 tok/s | 211 tok/s | 5 rounds, tau 9.2, verify 34 ms/round, propose 9.6 ms/round |

Kernel anchors (T=16 verify, Q5G32): IQ3_S-ratio synthetic shapes — 682–788 GB/s, head 862 GB/s;
T=64 prefill — 214 µs (19968×6656, ~80 TOPS), 318 µs (6656×19968) before split tuning.
VRAM ~19.4 GiB with the draft; token embeddings for the draft live in host memory.

## Validation

- CTest: `test_gguf`, `test_tokenizer`, `test_quant` — passing.
- `--batch-test 5`: `MATCH` for fp32 8192, q8 stream 16384, q4 stream 16384.
- stream vs resident: bit-exact ids (16k, 35k, 105k; including DFlash2 verify).
- Memory/mode: `ZEUS_KV_DEBUG=1` prints the selected mode, slots and free VRAM.
