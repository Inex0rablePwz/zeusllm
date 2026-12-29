// ZeusLLM — раннер Muse Glimmer 1.5 30B (muse-glimmer, GGUF, sm_86).
#pragma once
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "zeus/model.hpp"

namespace zeus::cuda {

class GlimmerRunner {
public:
    // max_ctx <= 0 -> контекст из GGUF (до 1M; KV масштабируется).
    explicit GlimmerRunner(const std::string& gguf_path, int max_ctx = 8192,
                           const std::string& draft_path = "");
    ~GlimmerRunner();

    GlimmerRunner(const GlimmerRunner&) = delete;
    GlimmerRunner& operator=(const GlimmerRunner&) = delete;

    // Прогнать промпт (token ids) и вернуть предсказанный следующий токен.
    int prefill(const std::vector<int>& tokens);
    // Один токен декода (после prefill или предыдущего step); возвращает следующий токен.
    int step(int token);
    // То же с логитами (softcap применён), для отладки/сэмплинга.
    std::vector<float> step_logits(int token);
    int prefill_logits(const std::vector<int>& tokens, std::vector<float>& logits);

    // DFlash (draft-gguf): спекулятивное декодирование.
    bool has_draft() const;
    // Построить draft KV-кэш по тапам промпта (после prefill).
    void draft_prefix();
    // Предложить 16 id (ids[0]=anchor); синхронно, результат на host.
    std::vector<int> draft_propose(int anchor);
    // Добавить rows (<=16) принятых тапов в draft-кэш с позиции base_pos.
    void draft_append(int base_pos, int rows);
    // Верификация 16 токенов с текущей pos_: target[i] = жадный токен после tokens[i].
    void verify_batch(const std::vector<int>& tokens, std::vector<int>& target);
    // Сдвинуть целевую позицию KV на k принятых токенов.
    void advance_pos(int k);

    void reset();
    int pos() const;
    int max_ctx() const;
    size_t vram_bytes() const;
    double upload_ms() const;
    const Tokenizer& tokenizer() const;
    // Рендер чат-шаблона из GGUF (Jinja-подмножество) и токенизация.
    // reasoning_effort: "low"|"medium"|"high"|"xhigh" (пусто -> значение шаблона по умолчанию).
    // current_date: YYYY-MM-DD (пусто -> текущая дата UTC).
    std::vector<int> chat_ids(const std::vector<std::pair<std::string, std::string>>& messages,
                              bool add_generation_prompt = true, const std::string& reasoning_effort = "",
                              const std::string& current_date = "") const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace zeus::cuda
