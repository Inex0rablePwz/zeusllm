[English](TESTS.md) | **Русский**

# ZeusLLM — тесты и проверка

Все проверки выполнялись на RTX 3090 24 GiB (sm_86), Qwen4-35B-A3B GSQ-RCO IQ3_XXS, CUDA 12.x.
Промпты `p512.txt` (560 ток.), `p1400.txt` (1610), `p3300.txt` (3500), `p6500.txt` (7000),
`p32k.txt` (35005), `p100k.txt` (105015) — повторяющийся тестовый текст; длинные промпты удобно
подавать через `--prompt-file`.

## 1. Юнит-тесты (`zeus_core`)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Покрытие: `test_gguf` (чтение GGUF v1–v3, KV, шарды), `test_tokenizer` (BPE encode/decode, спец-токены),
`test_quant` (декодеры квантов vs эталон).

## 1.1 Muse Glimmer 1.5 30B (`zeus-glimmer`)

```bash
./build-cuda/zeus-glimmer M.gguf --encode-chat --prompt "What is 37 times 19? Answer in digits only." \
  --chat --reasoning-effort low --current-date 2026-12-29

./build-cuda/zeus-glimmer M.gguf --tokens "200000 15" --max-new 4 --max-ctx 4096 --ids-only
# ожидается: 220 703 37 25

./build-cuda/zeus-glimmer M.gguf --draft-gguf D.gguf \
  --prompt "What is 37 times 19? Answer in digits only." --chat \
  --reasoning-effort low --current-date 2026-12-29 --max-new 60 --max-ctx 4096 --ids-only
```

Ожидается: короткий промпт `220 703 37 25`; ids чат-шаблона и greedy-выход совпадают с референсом
(`328 19669 200023 3668 373 220 2343 4332 ... 200008`, 46 токенов); DFlash: rounds=5, tau=9.2,
спекулятивные ids совпадают с обычным target-выходом. `test_jinja` в CTest проверяет ветвления, макросы,
изменение namespace, фильтры/тесты и обрезку пробелов.

## 2. Численная эквивалентность forward

### 2.1 Batched == последовательный (`--batch-test`)

```bash
./build-cuda/zeus-gpu model.gguf --tokens "9707 11 13 4872 78" --batch-test 5
```

Ожидаемый вывод: `batch preds: 10417 220 695 1079 13 MATCH`.

Проверяются три пути:
- `max_ctx=8192` (fp32 KV) → `MATCH`;
- `ZEUS_KV_STREAM=1 --max-ctx 16384` (q8 KV, stream) → `MATCH`;
- `ZEUS_KV_STREAM=1 ZEUS_KV_Q4=1 --max-ctx 16384` (q4 KV, stream) → `MATCH`.

### 2.2 KV streaming == resident

```bash
# один и тот же запрос в двух режимах, сравнить token id
./build-cuda/zeus-gpu model.gguf --max-ctx 131072 --prompt-file p100k.txt --max-new 4 --ids-only
./build-cuda/zeus-gpu model.gguf --max-ctx 1048576 --prompt-file p100k.txt --max-new 4 --ids-only
```

При `max_ctx=1048576` режим автоматически streaming (q8 в pinned host RAM). Проверено:
- 16k forced stream: ids совпадают с resident (генерация и DFlash2);
- 35k (p32k) и 105k (p100k) на 1M stream: ids бит-в-бит совпадают с resident 65k/131k.

### 2.3 DFlash2

```bash
./build-cuda/zeus-gpu model.gguf --dflash2 qwen4-dflash2.pack \
  --prompt-file p512.txt --max-new 1 --spec 32 --spec-m 5 --ids-only
```

Ожидается: `spec(m=5): 33 tok ... = 294–301 tok/s; accept=25/28 (89%), avg_keep=4.71`,
`draft 2.4–2.5 мс, verify 13.3–13.4 мс, rollback 0.1–0.2 мс`.
Для коротких промптов (<128 токенов) — авто-fallback на MTP (`ZEUS_DF2_MIN_PROMPT`).

## 3. Полный контекст 1M и память

```bash
ZEUS_KV_DEBUG=1 ./build-cuda/zeus-gpu model.gguf \
  --max-ctx 1048576 --dflash2 qwen4-dflash2.pack \
  --prompt-file p100k.txt --max-new 34 --spec 32 --spec-m 5 --ids-only
```

Ожидаемый debug-вывод: `mode=q8 stream=1 slots=20480 nblocks=262146 host=11.69 GiB`,
после `pf_init` свободно `1.8–2.8 GiB` VRAM (с DFlash2).

Профиль фаз prefill:

```bash
ZEUS_PF_PROF=1 ./build-cuda/zeus-gpu model.gguf --max-ctx 1048576 \
  --prompt-file p100k.txt --max-new 1 --ids-only
```

На последнем чанке p100k (~103k контекста): `qsa_idxscore ~165 мс`, `qsa_attn ~145 мс`,
`qsa_selrow ~25 мс`, `moe_exp ~105 мс`, общий чанк ~670 мс (~3.0k tok/s локально;
средний prefill по промпту 3.5–3.6k tok/s).

## 4. Бенчмарки (фиксированные команды)

```bash
P="$(cat p512.txt)"
./build-cuda/zeus-gpu model.gguf --dflash2 qwen4-dflash2.pack \
  --prompt "$P" --max-new 1 --spec 32 --spec-m 5 --ids-only

# длинный контекст
./build-cuda/zeus-gpu model.gguf --max-ctx 1048576 --dflash2 qwen4-dflash2.pack \
  --prompt-file p6500.txt --max-new 34 --spec 32 --spec-m 5 --ids-only
```

Результаты (3090 24 ГБ, DFlash2 m5):

| Промпт | Контекст | Prefill | Spec decode | Примечание |
| --- | ---: | ---: | ---: | --- |
| p512 (560) | 8192 | 3.75–3.85k tok/s | 294–301 tok/s | accept 25/28 (89%) |
| p1400 (1610) | 8192 | 5.0–5.2k tok/s | 261–279 tok/s | |
| p3300 (3500) | 8192 | ~5.0–5.1k tok/s | 227–237 tok/s | |
| p6500 (7000) | 8192 | ~5.0k tok/s | 219–227 tok/s | |
| p6500 (7001) | 1M stream | 4.55–4.61k tok/s | 88–95 tok/s | |
| p32k (35005) | 1M stream | 4.08–4.19k tok/s | 114–118 tok/s | |
| p100k (105015) | 1M stream | 3.24–3.56k tok/s | 94–96 tok/s | idxscore оптимизирован |
| p300k (315045) | 1M stream | ~2.06k tok/s | ~79 tok/s | |

Примечание: скорость и accept зависят от текста промпта (на повторяющемся тексте accept 20–40%,
на обычном — выше).
