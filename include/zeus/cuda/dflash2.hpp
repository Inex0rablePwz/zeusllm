// ZeusLLM — DFlash2 block drafter (Qwen4-35B-A3B, pack DF2P v1).
// 5-layer Qwen3-style drafter: taps [5][2048] -> fc -> hidden_norm -> per-layer KV ring;
// block [anchor, mask x7] -> 8-row non-causal attention over ring+block -> selector top-16 walk.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace zeus::cuda {

class DFlash2Drafter {
public:
    DFlash2Drafter();
    ~DFlash2Drafter();
    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    bool load(const std::string& pack_path, int max_ctx, void* stream, std::string* err);
    void reset_state();

    int n_embd() const;
    int mask_token() const;
    int max_drafts() const;
    const std::vector<int>& tap_layers() const;

    // taps: [n][ntaps * n_embd] device pointer (contiguous rows), positions pos0..pos0+n-1.
    bool context_add(const float* taps_dev, int n, int pos0, void* stream, std::string* err);
    // prompt ring: rows are stored in ring[(pos % ring_slots) * ntaps * n_embd].
    bool context_from_ring(const float* ring_dev, int ring_slots, int pos0, int n, void* stream, std::string* err);

    // emb_dev: [8][n_embd] float (anchor at row0, mask at rows 1..7), anchor_pos = position of anchor token.
    // Writes n_drafts (<=7) token ids to out_dev[0..n_drafts-1] and probs (optional).
    bool draft_block(const float* emb_dev, int anchor_tok, int anchor_pos, uint32_t head_type, const void* head_w,
                     int vocab, int n_drafts, void* stream, std::string* err, const void* head_q4 = nullptr);

    int32_t* out_draft_dev();
    float* out_prob_dev();
    float* embed_dev();
    size_t vram_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace zeus::cuda
