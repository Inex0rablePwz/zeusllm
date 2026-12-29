// ZeusLLM — CPU-эталонный forward моделей из GGUF (плотный Qwen3 и гибрид qwen35moe: GDN + attention + MoE).
// Нужен для проверки семантики графа; CUDA-путь подключается поверх тех же структур.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "zeus/gguf.hpp"
#include "zeus/quant.hpp"
#include "zeus/tokenizer.hpp"

namespace zeus {

enum class ArchKind {
    Dense,      // qwen3 / qwen2 / llama: RMSNorm + GQA + SwiGLU
    Qwen35Moe,  // qwen35moe: GDN (linear attn) + full attention каждые 4 слоя + MoE (256/8) + shared expert
    Qwen4Exp,   // qwen4exp: hyper-connections (4 потока) + GDN/attention QSA + MoE + PLE n-gram (шард 2)
};

struct ModelConfig {
    std::string arch;
    ArchKind kind = ArchKind::Dense;
    int n_layer = 0;       // исполняемые слои (block_count)
    int n_layer_all = 0;   // включая MTP-блок(и)
    int n_embd = 0;
    int n_ff = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int key_length = 0;    // head_dim для q/k
    int value_length = 0;  // head_dim для v
    int n_rot = 0;         // частичный RoPE (0 => key_length)
    int n_ctx = 0;
    float rms_eps = 1e-6f;
    float rope_freq_base = 10000.0f;
    int vocab = 0;
    bool tied_output = true;
    // MoE
    int n_expert = 0, n_expert_used = 0;
    int n_ff_exp = 0, n_ff_shexp = 0;
    float expert_weights_scale = 1.0f;
    // GDN / SSM
    int ssm_d_conv = 0, ssm_d_state = 0, ssm_n_group = 0, ssm_dt_rank = 0, ssm_d_inner = 0;
    int full_attention_interval = 4;
    std::vector<int> recurrent;  // 1 — GDN-слой, 0 — полный attention
    // qwen4exp: hyper-connections / QSA indexer / PLE
    int hc = 0, hc_low_rank = 0;
    int indexer_n_head = 0, indexer_head_size = 0, indexer_top_k = 0;
    std::vector<int> compress_ratio;  // 0 — плотный attention, >0 — QSA kpool
    int ple_ngram_size = 0, ple_heads_per_ngram = 0, ple_conv_kernel = 0, ple_eos_token_id = -1;
    int ple_n_heads = 0, ple_head_dim = 0;
    std::vector<uint32_t> ple_layer_multipliers;  // n_gram uint64 (усечены до uint32 при чтении)
    std::vector<uint64_t> ple_layer_mult64;
    std::vector<uint32_t> ple_head_offsets, ple_head_vocab_sizes;
    std::vector<int> ple_layers;
    std::vector<int> is_ple_layer;  // 0/1 по слоям
};

struct Layer {
    // общие нормы
    const uint8_t* attn_norm = nullptr;
    const uint8_t* post_attention_norm = nullptr;
    GgufType type_attn_norm = GgufType::F32, type_post_norm = GgufType::F32;
    // dense / attention
    const uint8_t* attn_q = nullptr;
    const uint8_t* attn_k = nullptr;
    const uint8_t* attn_v = nullptr;
    const uint8_t* attn_output = nullptr;
    const uint8_t* attn_q_norm = nullptr;
    const uint8_t* attn_k_norm = nullptr;
    GgufType type_q = GgufType::F32, type_k = GgufType::F32, type_v = GgufType::F32, type_o = GgufType::F32;
    // dense FFN
    const uint8_t* ffn_gate = nullptr;
    const uint8_t* ffn_up = nullptr;
    const uint8_t* ffn_down = nullptr;
    GgufType type_gate = GgufType::F32, type_up = GgufType::F32, type_down = GgufType::F32;
    // GDN-слой (qwen35moe)
    const uint8_t* ssm_wqkv = nullptr;      // attn_qkv.weight [n_embd, conv_dim]
    const uint8_t* ssm_wqkv_gate = nullptr; // attn_gate.weight [n_embd, value_dim] (z)
    const uint8_t* ssm_conv1d = nullptr;    // F32 [d_conv, conv_dim]
    const uint8_t* ssm_dt = nullptr;        // F32 [n_v_heads]
    const uint8_t* ssm_a = nullptr;         // F32 [n_v_heads]
    const uint8_t* ssm_beta = nullptr;      // [n_embd, n_v_heads]
    const uint8_t* ssm_alpha = nullptr;     // [n_embd, n_v_heads]
    const uint8_t* ssm_norm = nullptr;      // F32 [head_v_dim]
    const uint8_t* ssm_out = nullptr;       // [value_dim, n_embd]
    GgufType type_wqkv = GgufType::F32, type_wqkv_gate = GgufType::F32, type_beta = GgufType::F32,
             type_alpha = GgufType::F32, type_ssm_out = GgufType::F32;
    // MoE + shared expert
    const uint8_t* ffn_gate_inp = nullptr;        // F32 [n_embd, n_expert]
    const uint8_t* ffn_gate_inp_shexp = nullptr;  // F32 [n_embd]
    const uint8_t* ffn_gate_shexp = nullptr;
    const uint8_t* ffn_up_shexp = nullptr;
    const uint8_t* ffn_down_shexp = nullptr;
    const uint8_t* ffn_gate_exps = nullptr;       // [n_embd, n_ff_exp, n_expert]
    const uint8_t* ffn_up_exps = nullptr;
    const uint8_t* ffn_down_exps = nullptr;       // [n_ff_exp, n_embd, n_expert]
    GgufType type_gate_inp = GgufType::F32, type_gate_shexp = GgufType::F32, type_up_shexp = GgufType::F32,
             type_down_shexp = GgufType::F32;
    GgufType type_gate_exps = GgufType::F32, type_up_exps = GgufType::F32, type_down_exps = GgufType::F32;
    // qwen4exp: hyper-connections
    const uint8_t* hc_attn_norm = nullptr;         // F32 [hc*n_embd]
    const uint8_t* hc_attn_down_inject = nullptr;  // [hc*n_embd, hc_low_rank+hc]
    const uint8_t* hc_attn_up = nullptr;           // [hc_low_rank, hc*n_embd]
    const uint8_t* hc_ffn_norm = nullptr;
    const uint8_t* hc_ffn_down_inject = nullptr;
    const uint8_t* hc_ffn_up = nullptr;
    GgufType type_hc_down = GgufType::F32, type_hc_up = GgufType::F32;
    // qwen4exp: слитые GDN-тензоры и QSA indexer
    const uint8_t* ssm_beta_alpha = nullptr;  // [n_embd, 2*n_v_heads]
    GgufType type_beta_alpha = GgufType::F32;
    const uint8_t* idx_q_proj = nullptr;      // [n_embd, idx_n_head*idx_dim]
    const uint8_t* idx_k_proj = nullptr;      // [n_embd, idx_dim]
    const uint8_t* idx_q_norm = nullptr;      // F32 [idx_dim]
    const uint8_t* idx_k_norm = nullptr;      // F32 [idx_dim]
    GgufType type_idx_proj = GgufType::F32;
    // qwen4exp: PLE (только на ple-слое)
    const uint8_t* ple_key = nullptr;         // [n_embd, hc*n_embd]
    const uint8_t* ple_value = nullptr;       // [n_embd, n_embd]
    const uint8_t* ple_norm_key = nullptr;    // F32 [hc*n_embd]
    const uint8_t* ple_norm_query = nullptr;  // F32 [hc*n_embd]
    const uint8_t* ple_norm_conv = nullptr;   // F32 [hc*n_embd]
    const uint8_t* ple_conv1d = nullptr;      // [ple_conv_kernel, hc*n_embd]
    GgufType type_ple_conv = GgufType::F32;
};

// Состояние сессии: KV-кэш полного внимания + рекуррентные состояния GDN.
struct Session {
    int pos = 0;
    std::vector<std::vector<float>> k_cache;  // [layer][pos * n_head_kv * key_length]
    std::vector<std::vector<float>> v_cache;  // [layer][pos * n_head_kv * value_length]
    std::vector<std::vector<float>> conv_state;  // [layer][(d_conv-1) * conv_channels]
    std::vector<std::vector<float>> ssm_state;   // [layer][n_v_heads * ssm_d_state * ssm_d_state]
    // qwen4exp
    std::vector<int> tokens;                      // история токенов (для PLE n-грамм)
    std::vector<std::vector<float>> raw_seq;      // [layer] сырые токены (conv/pool история), [pos*channels]
    std::vector<std::vector<float>> ple_state;    // [layer] conv-история PLE (hist * hc_dim)
    std::vector<std::vector<float>> idx_raw;      // [layer] сырые indexer-ключи по токенам (pos * idx_dim)
    std::vector<std::vector<float>> idx_pool;     // [layer] пулированные indexer-ключи по блокам (block * idx_dim)
};

class Model {
public:
    explicit Model(const std::string& gguf_path);

    const ModelConfig& config() const { return cfg_; }
    const Tokenizer& tokenizer() const { return *tok_; }
    const std::string& path() const { return path_; }

    Session new_session() const;

    // Один токен на позиции s.pos; возвращает логиты словаря для этого токена.
    std::vector<float> step(Session& s, int token);

    // Жадная генерация (argmax, tie -> меньший id).
    std::vector<int> generate(Session& s, const std::vector<int>& prompt, int max_new);

    const TensorInfo* find_tensor(const std::string& name) const;
    // Данные тензора (mmap, любой шард) + тип/размерности/байты; nullptr если нет.
    const uint8_t* tensor_ptr(const std::string& name, GgufType* type = nullptr,
                              std::vector<uint64_t>* dims = nullptr, uint64_t* n_bytes = nullptr) const;
    const uint8_t* ple_table_ptr(GgufType* type = nullptr) const;

private:
    void load_dense();
    void load_qwen35moe();
    void matvec(const uint8_t* w, GgufType wt, int rows, int cols, const float* x, float* y) const;
    void rmsnorm(const float* x, const uint8_t* w, GgufType wt, int n, float eps, float* out) const;
    void rope_neox(float* x, int n_head, int head_dim, int pos, float freq_base);
    void rope_partial(float* x, int n_head, int head_dim, int n_rot, int pos, float freq_base) const;
    void load_f32(const uint8_t* p, GgufType t, int n, float* out) const;
    std::vector<float> step_dense(Session& s, int token);
    std::vector<float> step_qwen35moe(Session& s, int token);
    std::vector<float> attn_layer_qwen35(int il, const float* h, Session& s, int pos);
    std::vector<float> gdn_layer(int il, const float* h, Session& s);
    std::vector<float> moe_ffn(int il, const float* h);
    // qwen4exp
    void load_qwen4exp();
    std::vector<float> step_qwen4exp(Session& s, int token);
    void hc_mix(const float* res_hc, const uint8_t* w_norm, const uint8_t* w_down, bool down_has_inject,
                const uint8_t* w_up, GgufType type_down, GgufType type_up, float* mixed, float* inject) const;
    static void hc_combine(float* res_hc, const float* block_out, const float* inject, int n_embd, int hc);
    std::vector<float> gdn_layer_qwen4(int il, const float* h, Session& s);
    std::vector<float> attn_layer_qwen4(int il, const float* cur, Session& s, int pos);
    void ple_layer(int il, const float* emb, float* res_hc, Session& s, int pos) const;
    std::vector<float> ple_embedding(Session& s, int token, int pos) const;
    std::vector<float> token_embd_row(int token) const;

    std::string path_;
    std::vector<std::unique_ptr<GgufFile>> files_;
    ModelConfig cfg_;
    std::unique_ptr<Tokenizer> tok_;

    const uint8_t* token_embd_ = nullptr;
    GgufType type_embd_ = GgufType::F32;
    const uint8_t* output_norm_ = nullptr;
    GgufType type_output_norm_ = GgufType::F32;
    const uint8_t* output_ = nullptr;  // nullptr => tied output (token_embd)
    GgufType type_output_ = GgufType::F32;
    std::vector<Layer> layers_;
    // qwen4exp: финальный hyper-connection mixer и PLE-таблица (шард 2)
    const uint8_t* out_hc_norm_ = nullptr;
    const uint8_t* out_hc_down_ = nullptr;
    const uint8_t* out_hc_up_ = nullptr;
    GgufType type_out_hc_down_ = GgufType::F32, type_out_hc_up_ = GgufType::F32;
    const uint8_t* ple_table_ = nullptr;
    GgufType type_ple_table_ = GgufType::F32;
    int ple_table_rows_ = 0;
};

}  // namespace zeus
