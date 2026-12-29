[English](BENCHMARKS.md) | **Русский**

# ZeusLLM — бенчмарки

Стенд: RTX 3090 24 GiB (sm_86), CUDA 12.x, 12 CPU, 60 GiB RAM, Linux.
Модель: Qwen4-35B-A3B GSQ-RCO IQ3_XXS (`qwen4exp`, 40 слоёв + MTP `blk.40`), GGUF, 2 шарда.
Декодирование жадное (greedy); DFlash2 `--spec 32 --spec-m 5`, если не указано иное.
Скорость и accept зависят от промпта: на повторяющемся тексте accept ниже (20–40%), на обычном — выше.

## Короткий и средний контекст (по умолчанию `max_ctx=8192`)

| Промпт | Токенов | Prefill | Decode | Accept / примечание |
| --- | ---: | ---: | ---: | --- |
| p512 | 560 | 3.75–3.85k tok/s (146–149 мс) | **295–301 tok/s** | 25/28 (89%), avg_keep 4.71; draft 2.4–2.5 мс, verify 13.3–13.4 мс |
| p1400 | 1610 | 5.0–5.2k tok/s (313–321 мс) | 261–279 tok/s | 25/28 (89%) |
| p3300 | 3500 | ~5.0–5.1k tok/s (685–708 мс) | 227–237 tok/s | accept 64–75% (зависит от прогона) |
| p6500 | 7000 | ~5.0k tok/s (1388–1393 мс) | 219–227 tok/s | accept ~64–75% |
| короткий (9 ток.) | 9 | 36–37 мс | 222–229 tok/s | авто-MTP m=2 |

## Полный контекст 1M (KV streaming q8, `--max-ctx 1048576`)

Память на 1M: pinned host RAM под KV **11.69 GiB**; VRAM после `pf_init` свободно **1.81–2.84 GiB**
(с DFlash2, resident-слоты 20480 блоков/слой = 0.96 GiB, staging одного слоя 1.06 GiB).

| Промпт | Токенов | Prefill | Decode (spec m5) | Примечание |
| --- | ---: | ---: | ---: | --- |
| p6500 | 7001 | **4.55–4.61k tok/s** (1.52–1.54 с) | 88–95 tok/s | verify 18.8–19.2 мс |
| p32k | 35005 | 4.08–4.19k tok/s (8.36–8.63 с) | 114–118 tok/s | ids = resident; verify 20.8–20.9 мс |
| p100k | 105015 | 3.24–3.56k tok/s (29.5–32.4 с) | 94–96 tok/s | ids бит-в-бит = resident; verify 21.4–21.8 мс |
| p300k | 315045 | ~2.06k tok/s (153 с) | ~79 tok/s | verify 25.7 мс |

Сравнение с полностью резидентным q8 (для проверки стриминга): p6500 resident 4.74k vs stream 4.61k tok/s;
p32k resident 4.12k vs stream 4.08–4.19k; p100k resident 3.37k vs stream 3.24–3.56k tok/s.

## Профиль prefill на длинном контексте

Последний чанк p100k (~103k контекста, T=2019), 1M stream, после оптимизации indexer-скоринга:

| Фаза | Время | Доля |
| --- | ---: | ---: |
| qsa_idxscore (indexer scoring) | 164.6 мс | 25% |
| qsa_attn (sparse QSA attention) | 144.5 мс | 22% |
| qsa_selrow (отбор ячеек) | 24.6 мс | 4% |
| moe_exp + moe_rt + moe_shexp | 125.0 мс | 19% |
| GDN (qkv/conv/ssm/gnorm/out) | 113.9 мс | 17% |
| hyper-connections + PLE + head + проекции | ~93 мс | 14% |
| **Итого чанк** | **~669 мс** | 100% |

До оптимизации `qsa_idxscore` занимал 278 мс (36% чанка), prefill p100k был 3.24k tok/s;
после shared-тайлов (8 строк/блок, пулы тайлами 32) и 9-shuffle свёртки голов — 164.6 мс и 3.56k tok/s.

## Оптимизации, давшие основной выигрыш

- **DFlash2**: prequant активаций (`tgemv_q8_pre`), attention v2 (один блок на kv-head × 64-key chunk),
  R=ndraft+1 строк, draft-head по ndraft строкам, CUDA graph блока и `context_add` → p512 286 → 300 tok/s.
- **Prefill**: fused Q/K/V epilogue в QSA, fused GDN, fp16 de в MoE, TMat Q8, адаптивные чанки и `pf_scores`.
- **Длинный контекст**: q8/q4 KV, KV streaming с resident-слотами и CLOCK-resolve, staging prefill с H2D-префетчем
  на `stream2_`, тайловый bitmap-union по фактическому контексту, блочный indexer-скоринг (9 shuffle вместо 20).
- **Память**: qf-дубликаты весов только для `nextn.eh_proj` (−~2 GiB VRAM), GDN-снапшоты по `ZEUS_SNAP_ROWS`,
  ring-буферы (`idx_raw` 4096, `d_h_hist` 1024, fp16-зеркало KV 4096), адаптивный бюджет `pf_scores` до 256 MiB.

## Muse Glimmer 1.5 30B (`zeus-glimmer`)

RTX 3090 24 GiB, target `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf`, DFlash `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`,
greedy, чат-промпт 165 токенов (`--reasoning-effort low --current-date 2026-12-29`), ответ 46 токенов.

| Режим | Prefill | Decode | Детали |
| --- | ---: | ---: | --- |
| Только target | 1.14k p165 / 1.33k p512 tok/s | ~28 tok/s | INT8 IMMA/dp4a, веса Q5G32, M128 prefill-плитки |
| DFlash | 1.14k p165 / 1.33k p512 tok/s | 211 tok/s | 5 раундов, tau 9.2, verify 34 мс/раунд, propose 9.6 мс/раунд |

Опорные замеры ядер (T=16 verify, Q5G32): синтетические формы в пропорциях IQ3_S — 682–788 GB/s, голова 862 GB/s;
T=64 prefill — 214 мкс (19968×6656, ~80 TOPS), 318 мкс (6656×19968) до настройки split.
VRAM ~19.4 GiB с драфтером; эмбеддинги токенов для драфтера лежат в host-памяти.

## Валидация

- CTest: `test_gguf`, `test_tokenizer`, `test_quant` — проходят.
- `--batch-test 5`: `MATCH` для fp32 8192, q8 stream 16384, q4 stream 16384.
- stream vs resident: ids бит-в-бит (16k, 35k, 105k; включая DFlash2 verify).
- Память/режим: `ZEUS_KV_DEBUG=1` показывает выбранный режим, слоты и свободную VRAM.
