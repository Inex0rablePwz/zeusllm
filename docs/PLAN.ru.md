[English](PLAN.md) | **Русский**

# ZeusLLM — план и статус

Железо: один RTX 3090 24 GiB (sm_86), CUDA 12.x, 12 CPU, 60 GiB RAM.

## Сделано

- **M0 — фундамент**: GGUF-ридер (mmap, шарды, KV), BPE-токенизатор, декодеры квантов, CTest-тесты, CLI-утилиты.
- **M1 — Qwen4-35B-A3B**: `qwen4exp` (40 слоёв: 30 GDN + 10 QSA, hyper-connections, PLE, MoE 256×top-8 + shared).
- **M2 — CUDA sm_86**: TMat Q8 GEMV/GEMM, dense dp4a, fp16 tensor-core GEMM, fused GDN/HC/PLE/QSA epilogues, grouped MoE prefill, батчевый verify, CUDA graphs.
- **M3 — спекулятивный декод**: DFlash2-драфтер (`DF2P v1`, CUDA graph, selector lattice) + MTP fallback; p512 — ~300 tok/s (accept 89%).
- **M4 — полный контекст 1M**: q8/q4 KV, q8 indexer-пул → fp32, GPU-отбор ячеек без `mask[8192]`, KV streaming (pinned host RAM + resident-слоты + page_table resolve + staging prefill с префетчем), ring/адаптивные буферы.
- **Стабилизация**: тайловый bitmap-union по фактическому контексту (opt-in shared до 96 КБ), блочный indexer-скоринг (shared-тайлы на 8 строк, 9 shuffle вместо 20), fp32 indexer-пул, адаптивные `pf_scores`/Tmax.

## Текущие результаты

См. [`BENCHMARKS.ru.md`](BENCHMARKS.ru.md). Кратко: p512 — ~300 tok/s (DFlash2 m5), p1400–p6500 — 5.0–5.2k tok/s prefill; 1M-контекст со streaming: p6500 4.6k tok/s, p32k ~4.1k, p100k 3.3–3.5k, p300k ~2.1k prefill; decode 80–120 tok/s на длинном контексте.

## Дальше

- [ ] Ускорить prefill на длинном контексте: block-scores indexer на tensor cores / int8-shadow пула (сейчас `qsa_idxscore` ~28% времени чанка на 100k), оптимизация sparse attention.
- [ ] Кэш/переиспользование префикса (prefix cache/checkpoints) для диалогов.
- [ ] HTTP-сервер (OpenAI/Anthropic API) и слоты запросов.
- [ ] Эксперты в host RAM / тиры VRAM→RAM для карт < 24 GiB.
- [ ] Другие архитектуры (qwen35moe и др.) и дополнительные GPU (sm_80/sm_89/sm_120).
