// ZeusLLM — CUDA-рантайм qwen4exp (Qwen4-35B-A3B GSQ-RCO): декод-шаг на GPU (3090, sm_86).
// Веса (шард 1) один раз загружаются в VRAM в упакованном виде; PLE-таблица (шард 2) — mmap + сборка строк.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "zeus/model.hpp"

namespace zeus::cuda {

class Qwen4Runner {
public:
    explicit Qwen4Runner(const std::string& gguf_path, int max_ctx = 8192);
    ~Qwen4Runner();
    Qwen4Runner(const Qwen4Runner&) = delete;
    Qwen4Runner& operator=(const Qwen4Runner&) = delete;

    // Сброс состояния сессии (KV/GDN/PLE/позиция).
    void reset();

    // Один токен на текущей позиции; возвращает логиты (host).
    std::vector<float> step_logits(int token);
    // Один токен; возвращает жадный следующий токен (argmax на GPU).
    int step(int token);

    // MTP-драфтер (слой 40 из GGUF: blk.40.* + blk.40.nextn.*):
    //   h_mode 0 — нулевой h_prev (начало последовательности),
    //   h_mode 1 — h_nextn цели с позиции pos-1 (исторический буфер),
    //   h_mode 2 — h_nextn предыдущего шага MTP (цепочка драфтов).
    // Возвращает argmax-токен предсказания MTP для позиции pos+1 (драфт).
    int draft_step(int token, int pos, int h_mode);

    // Полноценный prefill промпта большими чанками (по умолчанию T=512): читает веса как есть через FP16 TC GEMM,
    // без снапшотов/отката. Обновляет KV/GDN/PLE состояния, позицию и d_h_hist для последующего decode/draft.
    // Возвращает жадное предсказание следующего токена после всего промпта.
    int prefill(const std::vector<int>& tokens);

    // Батчевый проход M<=8 токенов подряд (позиции pos..pos+M-1); возвращает argmax-предсказания для pos+1..pos+M.
    // Нужен для верификации MTP и короткого prefill. Состояние GDN/conv/PLE снапшотится по токенам батча.
    std::vector<int> step_batch(const std::vector<int>& tokens);
    // Откат к принятому префиксу keep токенов последнего step_batch (восстанавливает состояния и pos).
    void rollback_to(int keep);

    // DFlash2 block drafter (включается env ZEUS_DFLASH2=<pack|1>).
    bool dflash2_active() const;
    void dflash2_draft(int anchor, int pos, int n_drafts, std::vector<int>& out);
    void dflash2_add_verified(int keep);

    // Информация о последнем шаге.
    double upload_ms() const;
    size_t vram_bytes() const;

    const Model& model() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace zeus::cuda
