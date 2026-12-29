// ZeusLLM — DFlash-драфтер для Muse Glimmer 1.5 30B (dflash GGUF, M=16).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace zeus::cuda {

struct DraftWeightDesc {
    void* p = nullptr;
    uint32_t type = 0;
    int rows = 0, cols = 0, row_bytes = 0;
};

class GlimmerDraft {
public:
    // draft_path: GGUF dflash; out_head: целевая output.weight;
    // embed_bf16_host: целевая token_embd BF16 в host-памяти [V][H] (строки [row_bytes]).
    GlimmerDraft(const std::string& draft_path, const DraftWeightDesc& out_head,
                 const uint16_t* embed_bf16_host, size_t embed_row_bytes, cudaStream_t stream);
    ~GlimmerDraft();
    GlimmerDraft(const GlimmerDraft&) = delete;
    GlimmerDraft& operator=(const GlimmerDraft&) = delete;

    size_t vram_bytes() const;
    double upload_ms() const;

    // Захват target-тапов: в кольцо [5][W][H] (prefill) или [5][16][H] (verify).
    void capture_tap_ring(int tap, const float* res, int rows, int pos, cudaStream_t st);
    void capture_tap16(int tap, const float* res, int rows, cudaStream_t st);

    // Построить draft KV-кэш по последним min(prompt_pos, W) тапам из кольца.
    void prefix_ring(int prompt_pos, cudaStream_t st);
    // Добавить rows (<=16) принятых токенов из tap16 в кэш с позиции base_pos.
    void append_tap16(int base_pos, int rows, cudaStream_t st);
    // Сгенерировать 16 id (ids[0]=anchor, ids[1..15]=draft) для позиции pos.
    void propose(int pos, int anchor, std::vector<int>& ids_out, cudaStream_t st);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace zeus::cuda
