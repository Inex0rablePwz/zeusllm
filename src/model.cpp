// ZeusLLM — CPU-эталонный forward: плотный Qwen3 (RMSNorm/GQA/NEOX RoPE/SwiGLU) и
// гибрид qwen35moe (GDN linear attention + full attention каждые 4 слоя + MoE 256/8 + shared expert).
#include "zeus/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace zeus {

namespace {
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

void tensor_ptrs(const GgufFile& f, const std::string& name, const uint8_t*& ptr, GgufType& type) {
    for (const auto& t : f.tensors()) {
        if (t.name == name) {
            ptr = f.tensor_data(t);
            type = t.type;
            return;
        }
    }
    ptr = nullptr;
}
}  // namespace

Model::Model(const std::string& path) : path_(path) {
    files_ = GgufFile::open_split(path);
    if (files_.empty()) throw std::runtime_error("no gguf shards: " + path);
    const GgufFile& f = *files_[0];
    tok_ = std::make_unique<Tokenizer>(f);

    cfg_.arch = f.get_string("general.architecture", "");
    const std::string p = cfg_.arch + ".";
    cfg_.n_layer_all = static_cast<int>(f.get_u64(p + "block_count"));
    {
        const int n_nextn = static_cast<int>(f.get_u64(p + "nextn_predict_layers", 0));
        cfg_.n_layer = cfg_.n_layer_all - n_nextn;
    }
    cfg_.n_embd = static_cast<int>(f.get_u64(p + "embedding_length"));
    cfg_.n_ff = static_cast<int>(f.get_u64(p + "feed_forward_length", 0));
    cfg_.n_head = static_cast<int>(f.get_u64(p + "attention.head_count"));
    cfg_.n_head_kv = static_cast<int>(f.get_u64(p + "attention.head_count_kv", cfg_.n_head));
    cfg_.key_length = static_cast<int>(f.get_u64(p + "attention.key_length", 0));
    cfg_.value_length = static_cast<int>(f.get_u64(p + "attention.value_length", 0));
    if (cfg_.key_length == 0) cfg_.key_length = cfg_.n_embd / cfg_.n_head;
    if (cfg_.value_length == 0) cfg_.value_length = cfg_.key_length;
    cfg_.n_rot = static_cast<int>(f.get_u64(p + "rope.dimension_count", 0));
    if (cfg_.n_rot == 0) cfg_.n_rot = cfg_.key_length;
    cfg_.n_ctx = static_cast<int>(f.get_u64(p + "context_length", 0));
    cfg_.rms_eps = static_cast<float>(f.get_double(p + "attention.layer_norm_rms_epsilon", 1e-6));
    cfg_.rope_freq_base = static_cast<float>(f.get_double(p + "rope.freq_base", 10000.0));
    cfg_.vocab = tok_->vocab_size();
    cfg_.tied_output = true;
    for (const auto& file : files_) {
        for (const auto& t : file->tensors()) {
            if (t.name == "output.weight") cfg_.tied_output = false;
        }
    }
    // MoE / GDN параметры (для qwen35moe; для плотных моделей остаются нулями)
    cfg_.n_expert = static_cast<int>(f.get_u64(p + "expert_count", 0));
    cfg_.n_expert_used = static_cast<int>(f.get_u64(p + "expert_used_count", 0));
    cfg_.n_ff_exp = static_cast<int>(f.get_u64(p + "expert_feed_forward_length", 0));
    cfg_.n_ff_shexp = static_cast<int>(f.get_u64(p + "expert_shared_feed_forward_length", cfg_.n_ff));
    cfg_.expert_weights_scale = static_cast<float>(f.get_double(p + "expert_weights_scale", 1.0));
    cfg_.ssm_d_conv = static_cast<int>(f.get_u64(p + "ssm.conv_kernel", 0));
    cfg_.ssm_d_state = static_cast<int>(f.get_u64(p + "ssm.state_size", 0));
    cfg_.ssm_n_group = static_cast<int>(f.get_u64(p + "ssm.group_count", 0));
    cfg_.ssm_dt_rank = static_cast<int>(f.get_u64(p + "ssm.time_step_rank", 0));
    cfg_.ssm_d_inner = static_cast<int>(f.get_u64(p + "ssm.inner_size", 0));
    cfg_.full_attention_interval = static_cast<int>(f.get_u64(p + "full_attention_interval", 4));

    if (cfg_.arch == "qwen3" || cfg_.arch == "qwen2" || cfg_.arch == "llama") {
        cfg_.kind = ArchKind::Dense;
        load_dense();
    } else if (cfg_.arch == "qwen35moe") {
        cfg_.kind = ArchKind::Qwen35Moe;
        load_qwen35moe();
    } else if (cfg_.arch == "qwen4exp") {
        cfg_.kind = ArchKind::Qwen4Exp;
        load_qwen4exp();
    } else {
        throw std::runtime_error("arch not supported by CPU path yet: " + cfg_.arch);
    }
}

const TensorInfo* Model::find_tensor(const std::string& name) const {
    for (const auto& file : files_) {
        for (const auto& t : file->tensors()) {
            if (t.name == name) return &t;
        }
    }
    return nullptr;
}

const uint8_t* Model::tensor_ptr(const std::string& name, GgufType* type, std::vector<uint64_t>* dims,
                               uint64_t* n_bytes) const {
    for (const auto& file : files_) {
        for (const auto& t : file->tensors()) {
            if (t.name == name) {
                if (type) *type = t.type;
                if (dims) *dims = t.dims;
                if (n_bytes) *n_bytes = t.n_bytes;
                return file->tensor_data(t);
            }
        }
    }
    return nullptr;
}

const uint8_t* Model::ple_table_ptr(GgufType* type) const {
    if (type) *type = type_ple_table_;
    return ple_table_;
}

Session Model::new_session() const {
    Session s;
    s.pos = 0;
    s.k_cache.resize(cfg_.n_layer);
    s.v_cache.resize(cfg_.n_layer);
    s.conv_state.resize(cfg_.n_layer);
    s.ssm_state.resize(cfg_.n_layer);
    s.raw_seq.resize(cfg_.n_layer);
    s.ple_state.resize(cfg_.n_layer);
    s.idx_raw.resize(cfg_.n_layer);
    s.idx_pool.resize(cfg_.n_layer);
    if (cfg_.kind == ArchKind::Qwen35Moe || cfg_.kind == ArchKind::Qwen4Exp) {
        const int d_state = cfg_.ssm_d_state;
        const int key_dim = d_state * cfg_.ssm_n_group;
        const int head_v_dim = cfg_.ssm_d_inner / cfg_.ssm_dt_rank;
        const int value_dim = cfg_.ssm_d_inner;
        const int conv_channels = key_dim * 2 + value_dim;
        for (int il = 0; il < cfg_.n_layer; ++il) {
            if (cfg_.recurrent[il]) {
                s.conv_state[il].assign(static_cast<size_t>(cfg_.ssm_d_conv - 1) * conv_channels, 0.0f);
                s.ssm_state[il].assign(static_cast<size_t>(cfg_.ssm_dt_rank) * head_v_dim * d_state, 0.0f);
            }
            if (cfg_.kind == ArchKind::Qwen4Exp && cfg_.is_ple_layer[il]) {
                const int hist = (cfg_.ple_conv_kernel - 1) * cfg_.ple_ngram_size;
                s.ple_state[il].assign(static_cast<size_t>(hist) * cfg_.hc * cfg_.n_embd, 0.0f);
            }
        }
    }
    return s;
}

void Model::load_f32(const uint8_t* p, GgufType t, int n, float* out) const {
    if (t == GgufType::F32) {
        std::memcpy(out, p, static_cast<size_t>(n) * 4);
    } else {
        dequant_row(t, p, static_cast<uint64_t>(n), out);
    }
}

void Model::rmsnorm(const float* x, const uint8_t* w, GgufType wt, int n, float eps, float* out) const {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float scale = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
    if (wt == GgufType::F32) {
        const float* wf = reinterpret_cast<const float*>(w);
        for (int i = 0; i < n; ++i) out[i] = x[i] * scale * wf[i];
    } else {
        std::vector<float> wf(n);
        dequant_row(wt, w, static_cast<uint64_t>(n), wf.data());
        for (int i = 0; i < n; ++i) out[i] = x[i] * scale * wf[i];
    }
}

// y[rows] = W[rows, cols] * x[cols]; веса деквантуются на лету построчно (OpenMP по строкам, детерминированно).
void Model::matvec(const uint8_t* w, GgufType wt, int rows, int cols, const float* x, float* y) const {
    const TypeTraits tr = gguf_type_traits(wt);
    if (tr.block == 0) throw std::runtime_error("matvec: unsupported type");
    if (wt == GgufType::F32) {
        const float* wf = reinterpret_cast<const float*>(w);
#pragma omp parallel for schedule(static) if (rows >= 32)
        for (int r = 0; r < rows; ++r) {
            const float* row = wf + static_cast<size_t>(r) * cols;
            float acc = 0.0f;
            for (int c = 0; c < cols; ++c) acc += row[c] * x[c];
            y[r] = acc;
        }
        return;
    }
    const size_t row_bytes = static_cast<size_t>(cols / tr.block) * tr.bytes;
#pragma omp parallel if (rows >= 32)
    {
        std::vector<float> tmp(cols);
#pragma omp for schedule(static)
        for (int r = 0; r < rows; ++r) {
            dequant_row(wt, w + static_cast<size_t>(r) * row_bytes, static_cast<uint64_t>(cols), tmp.data());
            float acc = 0.0f;
            for (int c = 0; c < cols; ++c) acc += tmp[c] * x[c];
            y[r] = acc;
        }
    }
}

void Model::rope_neox(float* x, int n_head, int head_dim, int pos, float freq_base) {
    const int half = head_dim / 2;
    for (int h = 0; h < n_head; ++h) {
        float* v = x + h * head_dim;
        for (int i = 0; i < half; ++i) {
            const float theta = static_cast<float>(pos) * std::pow(freq_base, -2.0f * static_cast<float>(i) / head_dim);
            const float c = std::cos(theta), s = std::sin(theta);
            const float a = v[i], b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        }
    }
}

// Частичный RoPE (n_rot < head_dim), NEOX-пары (i, i+n_rot/2); theta_i = pos * base^(-2i/n_rot).
void Model::rope_partial(float* x, int n_head, int head_dim, int n_rot, int pos, float freq_base) const {
    if (n_rot <= 0) return;
    const int half = n_rot / 2;
    for (int h = 0; h < n_head; ++h) {
        float* v = x + h * head_dim;
        for (int i = 0; i < half; ++i) {
            const float theta = static_cast<float>(pos) * std::pow(freq_base, -2.0f * static_cast<float>(i) / n_rot);
            const float c = std::cos(theta), s = std::sin(theta);
            const float a = v[i], b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        }
    }
}

void Model::load_dense() {
    const GgufFile& f = *files_[0];
    token_embd_ = nullptr;
    for (const auto& t : f.tensors()) {
        if (t.name == "token_embd.weight") {
            token_embd_ = f.tensor_data(t);
            type_embd_ = t.type;
            break;
        }
    }
    if (!token_embd_) throw std::runtime_error("token_embd.weight not found");
    tensor_ptrs(f, "output_norm.weight", output_norm_, type_output_norm_);
    output_ = nullptr;
    for (const auto& file : files_) {
        if (const TensorInfo* t = find_tensor("output.weight")) {
            output_ = file->tensor_data(*t);
            type_output_ = t->type;
        }
    }
    layers_.assign(cfg_.n_layer, Layer{});
    auto get = [&](const std::string& name, const uint8_t*& ptr, GgufType& type) {
        ptr = nullptr;
        for (const auto& file : files_) {
            tensor_ptrs(*file, name, ptr, type);
            if (ptr) return;
        }
    };
    for (int il = 0; il < cfg_.n_layer; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        Layer& L = layers_[il];
        get(b + "attn_norm.weight", L.attn_norm, L.type_attn_norm);
        get(b + "attn_q.weight", L.attn_q, L.type_q);
        get(b + "attn_k.weight", L.attn_k, L.type_k);
        get(b + "attn_v.weight", L.attn_v, L.type_v);
        get(b + "attn_output.weight", L.attn_output, L.type_o);
        get(b + "attn_q_norm.weight", L.attn_q_norm, L.type_attn_norm);
        get(b + "attn_k_norm.weight", L.attn_k_norm, L.type_attn_norm);
        get(b + "ffn_norm.weight", L.post_attention_norm, L.type_post_norm);
        get(b + "ffn_gate.weight", L.ffn_gate, L.type_gate);
        get(b + "ffn_up.weight", L.ffn_up, L.type_up);
        get(b + "ffn_down.weight", L.ffn_down, L.type_down);
        if (!L.attn_q || !L.attn_k || !L.attn_v || !L.attn_output || !L.ffn_gate || !L.ffn_up || !L.ffn_down) {
            throw std::runtime_error("incomplete dense layer " + std::to_string(il));
        }
    }
}

void Model::load_qwen35moe() {
    const GgufFile& f = *files_[0];
    token_embd_ = nullptr;
    for (const auto& t : f.tensors()) {
        if (t.name == "token_embd.weight") {
            token_embd_ = f.tensor_data(t);
            type_embd_ = t.type;
            break;
        }
    }
    if (!token_embd_) throw std::runtime_error("token_embd.weight not found");
    tensor_ptrs(f, "output_norm.weight", output_norm_, type_output_norm_);
    output_ = nullptr;
    for (const auto& file : files_) {
        if (const TensorInfo* t = find_tensor("output.weight")) {
            output_ = file->tensor_data(*t);
            type_output_ = t->type;
        }
    }
    cfg_.recurrent.assign(cfg_.n_layer, 0);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        cfg_.recurrent[il] = ((il + 1) % cfg_.full_attention_interval != 0) ? 1 : 0;
    }
    // attention.recurrent_layers (если задан явным массивом)
    if (const Value* v = f.find(cfg_.arch + ".attention.recurrent_layers")) {
        if (std::holds_alternative<Array>(v->data)) {
            const Array& arr = v->array();
            const int esz = (arr.elem_type == ValueType::UINT32 || arr.elem_type == ValueType::INT32) ? 4 : 1;
            const int n = static_cast<int>(arr.raw.size() / esz);
            for (int il = 0; il < cfg_.n_layer && il < n; ++il) {
                cfg_.recurrent[il] = arr.raw[static_cast<size_t>(il) * esz] != 0 ? 1 : 0;
            }
        }
    }
    layers_.assign(cfg_.n_layer, Layer{});
    auto get = [&](const std::string& name, const uint8_t*& ptr, GgufType& type) {
        ptr = nullptr;
        for (const auto& file : files_) {
            tensor_ptrs(*file, name, ptr, type);
            if (ptr) return;
        }
    };
    for (int il = 0; il < cfg_.n_layer; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        Layer& L = layers_[il];
        get(b + "attn_norm.weight", L.attn_norm, L.type_attn_norm);
        get(b + "post_attention_norm.weight", L.post_attention_norm, L.type_post_norm);
        get(b + "ffn_gate_inp.weight", L.ffn_gate_inp, L.type_gate_inp);
        get(b + "ffn_gate_inp_shexp.weight", L.ffn_gate_inp_shexp, L.type_gate_inp);
        get(b + "ffn_gate_shexp.weight", L.ffn_gate_shexp, L.type_gate_shexp);
        get(b + "ffn_up_shexp.weight", L.ffn_up_shexp, L.type_up_shexp);
        get(b + "ffn_down_shexp.weight", L.ffn_down_shexp, L.type_down_shexp);
        get(b + "ffn_gate_exps.weight", L.ffn_gate_exps, L.type_gate_exps);
        get(b + "ffn_up_exps.weight", L.ffn_up_exps, L.type_up_exps);
        get(b + "ffn_down_exps.weight", L.ffn_down_exps, L.type_down_exps);
        if (cfg_.recurrent[il]) {
            get(b + "attn_qkv.weight", L.ssm_wqkv, L.type_wqkv);
            get(b + "attn_gate.weight", L.ssm_wqkv_gate, L.type_wqkv_gate);
            get(b + "ssm_conv1d.weight", L.ssm_conv1d, L.type_attn_norm);
            get(b + "ssm_dt.bias", L.ssm_dt, L.type_attn_norm);
            get(b + "ssm_a", L.ssm_a, L.type_attn_norm);
            get(b + "ssm_beta.weight", L.ssm_beta, L.type_beta);
            get(b + "ssm_alpha.weight", L.ssm_alpha, L.type_alpha);
            get(b + "ssm_norm.weight", L.ssm_norm, L.type_attn_norm);
            get(b + "ssm_out.weight", L.ssm_out, L.type_ssm_out);
            if (!L.ssm_wqkv || !L.ssm_wqkv_gate || !L.ssm_conv1d || !L.ssm_out) {
                throw std::runtime_error("incomplete GDN layer " + std::to_string(il));
            }
        } else {
            get(b + "attn_q.weight", L.attn_q, L.type_q);
            get(b + "attn_k.weight", L.attn_k, L.type_k);
            get(b + "attn_v.weight", L.attn_v, L.type_v);
            get(b + "attn_output.weight", L.attn_output, L.type_o);
            get(b + "attn_q_norm.weight", L.attn_q_norm, L.type_attn_norm);
            get(b + "attn_k_norm.weight", L.attn_k_norm, L.type_attn_norm);
            if (!L.attn_q || !L.attn_k || !L.attn_v || !L.attn_output) {
                throw std::runtime_error("incomplete attention layer " + std::to_string(il));
            }
        }
        if (!L.ffn_gate_inp || !L.ffn_gate_exps || !L.ffn_down_exps || !L.ffn_up_exps) {
            throw std::runtime_error("incomplete MoE layer " + std::to_string(il));
        }
    }
}

// ============================ Dense (Qwen3) ============================

std::vector<float> Model::step_dense(Session& s, int token) {
    const int ne = cfg_.n_embd;
    const int nh = cfg_.n_head, nkv = cfg_.n_head_kv;
    const int hd = cfg_.key_length, vd = cfg_.value_length;
    const int q_dim = nh * hd, kv_dim = nkv * hd, v_dim = nkv * vd;
    const int group = nh / nkv;
    const int pos = s.pos;

    std::vector<float> x(ne);
    {
        const TypeTraits tr = gguf_type_traits(type_embd_);
        const size_t row_bytes = static_cast<size_t>(ne / tr.block) * tr.bytes;
        dequant_row(type_embd_, token_embd_ + static_cast<size_t>(token) * row_bytes, static_cast<uint64_t>(ne), x.data());
    }
    std::vector<float> h(ne), q(q_dim), k(kv_dim), v(v_dim), attn(q_dim), o(ne), gate(cfg_.n_ff), up(cfg_.n_ff), act(cfg_.n_ff);
    std::vector<float> wn(std::max(ne, hd));
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int il = 0; il < cfg_.n_layer; ++il) {
        const Layer& L = layers_[il];
        rmsnorm(x.data(), L.attn_norm, L.type_attn_norm, ne, cfg_.rms_eps, h.data());
        matvec(L.attn_q, L.type_q, q_dim, ne, h.data(), q.data());
        matvec(L.attn_k, L.type_k, kv_dim, ne, h.data(), k.data());
        matvec(L.attn_v, L.type_v, v_dim, ne, h.data(), v.data());
        if (L.attn_q_norm) {
            load_f32(L.attn_q_norm, L.type_attn_norm, hd, wn.data());
            for (int hh = 0; hh < nh; ++hh) {
                float* vq = q.data() + hh * hd;
                double ss = 0.0;
                for (int i = 0; i < hd; ++i) ss += static_cast<double>(vq[i]) * vq[i];
                const float sc = 1.0f / std::sqrt(static_cast<float>(ss / hd) + cfg_.rms_eps);
                for (int i = 0; i < hd; ++i) vq[i] = vq[i] * sc * wn[i];
            }
        }
        if (L.attn_k_norm) {
            load_f32(L.attn_k_norm, L.type_attn_norm, hd, wn.data());
            for (int hh = 0; hh < nkv; ++hh) {
                float* vk = k.data() + hh * hd;
                double ss = 0.0;
                for (int i = 0; i < hd; ++i) ss += static_cast<double>(vk[i]) * vk[i];
                const float sc = 1.0f / std::sqrt(static_cast<float>(ss / hd) + cfg_.rms_eps);
                for (int i = 0; i < hd; ++i) vk[i] = vk[i] * sc * wn[i];
            }
        }
        rope_neox(q.data(), nh, hd, pos, cfg_.rope_freq_base);
        rope_neox(k.data(), nkv, hd, pos, cfg_.rope_freq_base);
        auto& kc = s.k_cache[il];
        auto& vc = s.v_cache[il];
        kc.insert(kc.end(), k.begin(), k.end());
        vc.insert(vc.end(), v.begin(), v.end());
        const int npos = pos + 1;
        std::vector<float> scores(npos);
        for (int hh = 0; hh < nh; ++hh) {
            const int kvh = hh / group;
            const float* qh = q.data() + hh * hd;
            float maxs = -1e30f;
            for (int t = 0; t < npos; ++t) {
                const float* kt = kc.data() + static_cast<size_t>(t) * kv_dim + kvh * hd;
                float dot = 0.0f;
                for (int i = 0; i < hd; ++i) dot += qh[i] * kt[i];
                scores[t] = dot * scale;
                if (scores[t] > maxs) maxs = scores[t];
            }
            float sum = 0.0f;
            for (int t = 0; t < npos; ++t) { scores[t] = std::exp(scores[t] - maxs); sum += scores[t]; }
            float* oh = attn.data() + hh * vd;
            std::fill(oh, oh + vd, 0.0f);
            for (int t = 0; t < npos; ++t) {
                const float p = scores[t] / sum;
                const float* vt = vc.data() + static_cast<size_t>(t) * v_dim + kvh * vd;
                for (int i = 0; i < vd; ++i) oh[i] += p * vt[i];
            }
        }
        matvec(L.attn_output, L.type_o, ne, q_dim, attn.data(), o.data());
        for (int i = 0; i < ne; ++i) x[i] += o[i];
        rmsnorm(x.data(), L.post_attention_norm, L.type_post_norm, ne, cfg_.rms_eps, h.data());
        matvec(L.ffn_gate, L.type_gate, cfg_.n_ff, ne, h.data(), gate.data());
        matvec(L.ffn_up, L.type_up, cfg_.n_ff, ne, h.data(), up.data());
        for (int i = 0; i < cfg_.n_ff; ++i) act[i] = silu(gate[i]) * up[i];
        matvec(L.ffn_down, L.type_down, ne, cfg_.n_ff, act.data(), o.data());
        for (int i = 0; i < ne; ++i) x[i] += o[i];
    }
    s.pos = pos + 1;
    rmsnorm(x.data(), output_norm_, type_output_norm_, ne, cfg_.rms_eps, h.data());
    std::vector<float> logits(cfg_.vocab);
    matvec(output_ ? output_ : token_embd_, output_ ? type_output_ : type_embd_, cfg_.vocab, ne, h.data(), logits.data());
    return logits;
}

// ============================ qwen35moe ============================

std::vector<float> Model::attn_layer_qwen35(int il, const float* h, Session& s, int pos) {
    const Layer& L = layers_[il];
    const int ne = cfg_.n_embd;
    const int nh = cfg_.n_head, nkv = cfg_.n_head_kv;
    const int hd = cfg_.key_length;  // 256
    const int q_dim = nh * hd;       // 4096
    const int kv_dim = nkv * hd;     // 512
    const int group = nh / nkv;      // 8
    const int pos_in = pos;

    std::vector<float> qfull(2 * q_dim);
    matvec(L.attn_q, L.type_q, 2 * q_dim, ne, h, qfull.data());
    std::vector<float> k(kv_dim), v(kv_dim);
    matvec(L.attn_k, L.type_k, kv_dim, ne, h, k.data());
    matvec(L.attn_v, L.type_v, kv_dim, ne, h, v.data());

    // q/k norm по головам (RMSNorm head_dim)
    std::vector<float> q(q_dim), gate(q_dim), wn(hd);
    load_f32(L.attn_q_norm, L.type_attn_norm, hd, wn.data());
    for (int hh = 0; hh < nh; ++hh) {
        const float* src = qfull.data() + hh * 2 * hd;
        float* dst = q.data() + hh * hd;
        float* gdst = gate.data() + hh * hd;
        double ss = 0.0;
        for (int i = 0; i < hd; ++i) ss += static_cast<double>(src[i]) * src[i];
        const float sc = 1.0f / std::sqrt(static_cast<float>(ss / hd) + cfg_.rms_eps);
        for (int i = 0; i < hd; ++i) {
            dst[i] = src[i] * sc * wn[i];
            gdst[i] = src[hd + i];
        }
    }
    load_f32(L.attn_k_norm, L.type_attn_norm, hd, wn.data());
    for (int hh = 0; hh < nkv; ++hh) {
        float* vk = k.data() + hh * hd;
        double ss = 0.0;
        for (int i = 0; i < hd; ++i) ss += static_cast<double>(vk[i]) * vk[i];
        const float sc = 1.0f / std::sqrt(static_cast<float>(ss / hd) + cfg_.rms_eps);
        for (int i = 0; i < hd; ++i) vk[i] = vk[i] * sc * wn[i];
    }
    rope_partial(q.data(), nh, hd, cfg_.n_rot, pos_in, cfg_.rope_freq_base);
    rope_partial(k.data(), nkv, hd, cfg_.n_rot, pos_in, cfg_.rope_freq_base);

    auto& kc = s.k_cache[il];
    auto& vc = s.v_cache[il];
    kc.insert(kc.end(), k.begin(), k.end());
    vc.insert(vc.end(), v.begin(), v.end());
    const int npos = pos_in + 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<float> attn(q_dim), scores(npos);
    for (int hh = 0; hh < nh; ++hh) {
        const int kvh = hh / group;
        const float* qh = q.data() + hh * hd;
        float maxs = -1e30f;
        for (int t = 0; t < npos; ++t) {
            const float* kt = kc.data() + static_cast<size_t>(t) * kv_dim + kvh * hd;
            float dot = 0.0f;
            for (int i = 0; i < hd; ++i) dot += qh[i] * kt[i];
            scores[t] = dot * scale;
            if (scores[t] > maxs) maxs = scores[t];
        }
        float sum = 0.0f;
        for (int t = 0; t < npos; ++t) { scores[t] = std::exp(scores[t] - maxs); sum += scores[t]; }
        float* oh = attn.data() + hh * hd;
        std::fill(oh, oh + hd, 0.0f);
        for (int t = 0; t < npos; ++t) {
            const float p = scores[t] / sum;
            const float* vt = vc.data() + static_cast<size_t>(t) * kv_dim + kvh * hd;
            for (int i = 0; i < hd; ++i) oh[i] += p * vt[i];
        }
    }
    // выходной гейт: sigmoid(gate) * attn_out
    for (int i = 0; i < q_dim; ++i) attn[i] *= sigmoid(gate[i]);
    std::vector<float> out(ne);
    matvec(L.attn_output, L.type_o, ne, q_dim, attn.data(), out.data());
    return out;
}

std::vector<float> Model::gdn_layer(int il, const float* h, Session& s) {
    const Layer& L = layers_[il];
    const int ne = cfg_.n_embd;
    const int d_state = cfg_.ssm_d_state;        // 128 = head_k_dim = head_v_dim
    const int n_k_heads = cfg_.ssm_n_group;      // 16
    const int n_v_heads = cfg_.ssm_dt_rank;      // 32
    const int head_v_dim = cfg_.ssm_d_inner / n_v_heads;  // 128
    const int key_dim = d_state * n_k_heads;     // 2048
    const int value_dim = head_v_dim * n_v_heads;  // 4096
    const int conv_dim = key_dim * 2 + value_dim;  // 8192
    const int K = cfg_.ssm_d_conv;               // 4
    const int rep = n_v_heads / n_k_heads;       // 2

    std::vector<float> qkv(conv_dim), z(value_dim);
    matvec(L.ssm_wqkv, L.type_wqkv, conv_dim, ne, h, qkv.data());
    matvec(L.ssm_wqkv_gate, L.type_wqkv_gate, value_dim, ne, h, z.data());

    std::vector<float> beta_in(n_v_heads), alpha_in(n_v_heads);
    matvec(L.ssm_beta, L.type_beta, n_v_heads, ne, h, beta_in.data());
    matvec(L.ssm_alpha, L.type_alpha, n_v_heads, ne, h, alpha_in.data());
    std::vector<float> dt(n_v_heads), sa(n_v_heads), beta(n_v_heads), gate(n_v_heads);
    load_f32(L.ssm_dt, L.type_attn_norm, n_v_heads, dt.data());
    load_f32(L.ssm_a, L.type_attn_norm, n_v_heads, sa.data());
    for (int i = 0; i < n_v_heads; ++i) {
        beta[i] = sigmoid(beta_in[i]);
        gate[i] = softplus(alpha_in[i] + dt[i]) * sa[i];
    }

    // depthwise conv1d по каналам: new_state = [state_1, state_2, qkv]; out = silu(sum_k w[k,c]*win[k])
    const float* cw = reinterpret_cast<const float*>(L.ssm_conv1d);
    std::vector<float>& cstate = s.conv_state[il];
    std::vector<float> conv(conv_dim);
#pragma omp parallel for schedule(static) if (conv_dim >= 256)
    for (int c = 0; c < conv_dim; ++c) {
        float* hist = cstate.data() + static_cast<size_t>(c) * (K - 1);
        float win[8];
        for (int k = 0; k < K - 1; ++k) win[k] = hist[k];
        win[K - 1] = qkv[c];
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += win[k] * cw[static_cast<size_t>(c) * K + k];
        conv[c] = silu(acc);
        for (int k = 0; k < K - 1; ++k) hist[k] = win[k + 1];
    }

    // l2-норма q и k по головам: x / sqrt(sum(x^2) + eps)
    auto l2norm_heads = [&](float* x, int heads) {
        for (int hh = 0; hh < heads; ++hh) {
            float* v = x + hh * d_state;
            double ss = 0.0;
            for (int i = 0; i < d_state; ++i) ss += static_cast<double>(v[i]) * v[i];
            const float sc = 1.0f / std::sqrt(static_cast<float>(ss) + cfg_.rms_eps);
            for (int i = 0; i < d_state; ++i) v[i] *= sc;
        }
    };
    float* q = conv.data();
    float* k = conv.data() + key_dim;
    float* v = conv.data() + 2 * key_dim;
    l2norm_heads(q, n_k_heads);
    l2norm_heads(k, n_k_heads);

    // GDN-рекуррентность: M[j*S + i], j — v-измерение, i — k-измерение; M *= exp(g); delta = beta*(v - M k);
    // M[j] += delta[j] * k; out[j] = dot(M[j], q) / sqrt(S).
    std::vector<float>& st = s.ssm_state[il];
    std::vector<float> core(value_dim);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d_state));
#pragma omp parallel for schedule(static) if (n_v_heads >= 8)
    for (int hv = 0; hv < n_v_heads; ++hv) {
        const int kh = hv % n_k_heads;
        const int qh = hv % n_k_heads;
        (void)rep;
        const float* kd = k + kh * d_state;
        const float* qd = q + qh * d_state;
        const float* vd = v + hv * head_v_dim;
        float* M = st.data() + static_cast<size_t>(hv) * d_state * head_v_dim;
        const float decay = std::exp(gate[hv]);
        const float b = beta[hv];
        for (int j = 0; j < head_v_dim; ++j) {
            float* row = M + static_cast<size_t>(j) * d_state;
            float dotk = 0.0f, dotq = 0.0f;
            for (int i = 0; i < d_state; ++i) row[i] *= decay;
            for (int i = 0; i < d_state; ++i) dotk += row[i] * kd[i];
            const float delta = (vd[j] - dotk) * b;
            for (int i = 0; i < d_state; ++i) row[i] += delta * kd[i];
            for (int i = 0; i < d_state; ++i) dotq += row[i] * qd[i];
            core[hv * head_v_dim + j] = dotq * scale;
        }
    }

    // gated RMSNorm по головам: rmsnorm(core, ssm_norm) * silu(z)
    std::vector<float> snorm(head_v_dim), final_out(value_dim);
    load_f32(L.ssm_norm, L.type_attn_norm, head_v_dim, snorm.data());
    for (int hv = 0; hv < n_v_heads; ++hv) {
        const float* c = core.data() + hv * head_v_dim;
        const float* zz = z.data() + hv * head_v_dim;
        double ss = 0.0;
        for (int i = 0; i < head_v_dim; ++i) ss += static_cast<double>(c[i]) * c[i];
        const float sc = 1.0f / std::sqrt(static_cast<float>(ss / head_v_dim) + cfg_.rms_eps);
        for (int i = 0; i < head_v_dim; ++i) {
            final_out[hv * head_v_dim + i] = c[i] * sc * snorm[i] * silu(zz[i]);
        }
    }
    std::vector<float> out(ne);
    matvec(L.ssm_out, L.type_ssm_out, ne, value_dim, final_out.data(), out.data());
    return out;
}

std::vector<float> Model::moe_ffn(int il, const float* h) {
    const Layer& L = layers_[il];
    const int ne = cfg_.n_embd;
    const int n_exp = cfg_.n_expert;
    const int k = cfg_.n_expert_used;
    const int n_ff = cfg_.n_ff_exp;
    const int n_ff_shexp = cfg_.n_ff_shexp;

    std::vector<float> logits(n_exp);
    matvec(L.ffn_gate_inp, L.type_gate_inp, n_exp, ne, h, logits.data());
    float mx = -1e30f;
    for (float v : logits) mx = std::max(mx, v);
    float sum = 0.0f;
    for (float& v : logits) { v = std::exp(v - mx); sum += v; }
    for (float& v : logits) v /= sum;
    std::vector<int> idx(n_exp);
    for (int i = 0; i < n_exp; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });
    float wsum = 0.0f;
    for (int i = 0; i < k; ++i) wsum += logits[idx[i]];
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    float wmul = (cfg_.expert_weights_scale != 0.0f && cfg_.expert_weights_scale != 1.0f) ? cfg_.expert_weights_scale : 1.0f;

    const TypeTraits tg = gguf_type_traits(L.type_gate_exps);
    const TypeTraits td = gguf_type_traits(L.type_down_exps);
    const size_t row_bytes_g = static_cast<size_t>(ne / tg.block) * tg.bytes;
    const size_t row_bytes_d = static_cast<size_t>(n_ff / td.block) * td.bytes;
    const size_t exp_off_g = static_cast<size_t>(n_ff) * row_bytes_g;
    const size_t exp_off_d = static_cast<size_t>(ne) * row_bytes_d;

    std::vector<float> out(ne, 0.0f), g(n_ff), u(n_ff), hid(n_ff), de(ne);
    for (int i = 0; i < k; ++i) {
        const int e = idx[i];
        const float w = logits[e] / wsum * wmul;
        matvec(L.ffn_gate_exps + e * exp_off_g, L.type_gate_exps, n_ff, ne, h, g.data());
        matvec(L.ffn_up_exps + e * exp_off_g, L.type_up_exps, n_ff, ne, h, u.data());
        for (int j = 0; j < n_ff; ++j) hid[j] = silu(g[j]) * u[j];
        matvec(L.ffn_down_exps + e * exp_off_d, L.type_down_exps, ne, n_ff, hid.data(), de.data());
        for (int j = 0; j < ne; ++j) out[j] += w * de[j];
    }
    // shared expert + sigmoid gate
    if (L.ffn_gate_shexp && L.ffn_up_shexp && L.ffn_down_shexp) {
        std::vector<float> sg(n_ff_shexp), su(n_ff_shexp), sh(n_ff_shexp), sd(ne);
        matvec(L.ffn_gate_shexp, L.type_gate_shexp, n_ff_shexp, ne, h, sg.data());
        matvec(L.ffn_up_shexp, L.type_up_shexp, n_ff_shexp, ne, h, su.data());
        for (int j = 0; j < n_ff_shexp; ++j) sh[j] = silu(sg[j]) * su[j];
        matvec(L.ffn_down_shexp, L.type_down_shexp, ne, n_ff_shexp, sh.data(), sd.data());
        std::vector<float> gw(ne);
        load_f32(L.ffn_gate_inp_shexp, L.type_gate_inp, ne, gw.data());
        float dot = 0.0f;
        for (int j = 0; j < ne; ++j) dot += gw[j] * h[j];
        const float gs = sigmoid(dot);
        for (int j = 0; j < ne; ++j) out[j] += gs * sd[j];
    }
    return out;
}

std::vector<float> Model::step_qwen35moe(Session& s, int token) {
    const int ne = cfg_.n_embd;
    const int pos = s.pos;
    std::vector<float> x(ne);
    {
        const TypeTraits tr = gguf_type_traits(type_embd_);
        const size_t row_bytes = static_cast<size_t>(ne / tr.block) * tr.bytes;
        dequant_row(type_embd_, token_embd_ + static_cast<size_t>(token) * row_bytes, static_cast<uint64_t>(ne), x.data());
    }
    std::vector<float> h(ne), cur(ne), tmp(ne);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        const Layer& L = layers_[il];
        rmsnorm(x.data(), L.attn_norm, L.type_attn_norm, ne, cfg_.rms_eps, h.data());
        cur = cfg_.recurrent[il] ? gdn_layer(il, h.data(), s) : attn_layer_qwen35(il, h.data(), s, pos);
        for (int i = 0; i < ne; ++i) x[i] += cur[i];
        rmsnorm(x.data(), L.post_attention_norm, L.type_post_norm, ne, cfg_.rms_eps, h.data());
        tmp = moe_ffn(il, h.data());
        for (int i = 0; i < ne; ++i) x[i] += tmp[i];
    }
    s.pos = pos + 1;
    rmsnorm(x.data(), output_norm_, type_output_norm_, ne, cfg_.rms_eps, h.data());
    std::vector<float> logits(cfg_.vocab);
    matvec(output_ ? output_ : token_embd_, output_ ? type_output_ : type_embd_, cfg_.vocab, ne, h.data(), logits.data());
    return logits;
}

std::vector<float> Model::step(Session& s, int token) {
    if (cfg_.kind == ArchKind::Qwen4Exp) return step_qwen4exp(s, token);
    if (cfg_.kind == ArchKind::Qwen35Moe) return step_qwen35moe(s, token);
    return step_dense(s, token);
}

std::vector<int> Model::generate(Session& s, const std::vector<int>& prompt, int max_new) {
    std::vector<int> out;
    std::vector<float> logits;
    for (int t : prompt) logits = step(s, t);
    for (int i = 0; i < max_new; ++i) {
        int best = 0;
        for (int j = 1; j < static_cast<int>(logits.size()); ++j) {
            if (logits[j] > logits[best]) best = j;
        }
        out.push_back(best);
        logits = step(s, best);
    }
    return out;
}

// ============================ qwen4exp ============================
// Граф: hyper-connections (hc=4 потока residual) + GDN/attention(QSA) + MoE(256/8)+shared + PLE n-граммы (слой 1).
// Эталонная семантика блока qwen4exp на C++.

namespace {
inline float signf(float x) { return (x > 0.0f) - (x < 0.0f); }

void get_array_u64(const GgufFile& f, const std::string& key, std::vector<uint64_t>& out) {
    out.clear();
    const Value* v = f.find(key);
    if (!v) return;
    if (!std::holds_alternative<Array>(v->data)) {
        out.push_back(v->u64());
        return;
    }
    const Array& a = v->array();
    int esz = 4;
    switch (a.elem_type) {
        case ValueType::UINT8: case ValueType::INT8: case ValueType::BOOL: esz = 1; break;
        case ValueType::UINT16: case ValueType::INT16: esz = 2; break;
        case ValueType::UINT64: case ValueType::INT64: esz = 8; break;
        default: esz = 4;
    }
    const int n = static_cast<int>(a.raw.size() / esz);
    out.resize(n);
    for (int i = 0; i < n; ++i) {
        if (esz == 8) { uint64_t x; std::memcpy(&x, a.raw.data() + i * 8, 8); out[i] = x; }
        else if (esz == 4) { int32_t x; std::memcpy(&x, a.raw.data() + i * 4, 4); out[i] = static_cast<uint64_t>(static_cast<int64_t>(x)); }
        else if (esz == 2) { int16_t x; std::memcpy(&x, a.raw.data() + i * 2, 2); out[i] = static_cast<uint64_t>(x); }
        else { out[i] = a.raw[i]; }
    }
}
}  // namespace

void Model::load_qwen4exp() {
    const GgufFile& f = *files_[0];
    const std::string p = cfg_.arch + ".";
    cfg_.hc = static_cast<int>(f.get_u64(p + "hyper_connection.count", 0));
    cfg_.hc_low_rank = static_cast<int>(f.get_u64(p + "hyper_connection.low_rank", 0));
    cfg_.indexer_n_head = static_cast<int>(f.get_u64(p + "attention.indexer.head_count", 0));
    cfg_.indexer_head_size = static_cast<int>(f.get_u64(p + "attention.indexer.key_length", 0));
    cfg_.indexer_top_k = static_cast<int>(f.get_u64(p + "attention.indexer.top_k", 0));
    std::vector<uint64_t> cr;
    get_array_u64(f, p + "attention.compress_ratios", cr);
    cfg_.compress_ratio.assign(cfg_.n_layer_all, 0);
    for (int il = 0; il < cfg_.n_layer_all && il < static_cast<int>(cr.size()); ++il) cfg_.compress_ratio[il] = static_cast<int>(cr[il]);
    // PLE
    cfg_.ple_ngram_size = static_cast<int>(f.get_u64(p + "ple.ngram_size", 0));
    cfg_.ple_heads_per_ngram = static_cast<int>(f.get_u64(p + "ple.heads_per_ngram", 0));
    cfg_.ple_conv_kernel = static_cast<int>(f.get_u64(p + "ple.conv_kernel", 0));
    cfg_.ple_eos_token_id = static_cast<int>(f.get_u64(p + "ple.eos_token_id", 0));
    cfg_.ple_head_dim = static_cast<int>(f.get_u64(p + "embedding_length_per_layer_input", 0));
    cfg_.ple_n_heads = cfg_.ple_ngram_size > 0 ? (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram : 0;
    std::vector<uint64_t> pl, lm, ho, hv;
    get_array_u64(f, p + "ple.layers", pl);
    get_array_u64(f, p + "ple.layer_multipliers", lm);
    get_array_u64(f, p + "ple.head_offsets", ho);
    get_array_u64(f, p + "ple.head_vocab_sizes", hv);
    cfg_.ple_layers.clear();
    for (uint64_t x : pl) cfg_.ple_layers.push_back(static_cast<int>(x));
    cfg_.ple_layer_mult64 = lm;
    cfg_.ple_layer_multipliers.assign(lm.begin(), lm.end());
    cfg_.ple_head_offsets.assign(ho.begin(), ho.end());
    cfg_.ple_head_vocab_sizes.assign(hv.begin(), hv.end());
    cfg_.is_ple_layer.assign(cfg_.n_layer_all, 0);
    for (int il : cfg_.ple_layers) if (il >= 0 && il < cfg_.n_layer) cfg_.is_ple_layer[il] = 1;

    auto get = [&](const std::string& name, const uint8_t*& ptr, GgufType& type) {
        ptr = nullptr;
        for (const auto& file : files_) {
            tensor_ptrs(*file, name, ptr, type);
            if (ptr) return;
        }
    };
    get("token_embd.weight", token_embd_, type_embd_);
    if (!token_embd_) throw std::runtime_error("token_embd.weight not found");
    get("output.weight", output_, type_output_);
    if (!output_) throw std::runtime_error("output.weight not found");
    tensor_ptrs(f, "output_hc_norm.weight", out_hc_norm_, type_output_norm_);
    tensor_ptrs(f, "output_hc_down.weight", out_hc_down_, type_out_hc_down_);
    tensor_ptrs(f, "output_hc_up.weight", out_hc_up_, type_out_hc_up_);
    // PLE-таблица в шарде 2 (mmap, читаем строки по мере надобности)
    ple_table_ = nullptr;
    for (const auto& file : files_) {
        for (const auto& t : file->tensors()) {
            if (t.name == "per_layer_token_embd.weight") {
                ple_table_ = file->tensor_data(t);
                type_ple_table_ = t.type;
                ple_table_rows_ = static_cast<int>(t.rows());
            }
        }
    }
    cfg_.recurrent.assign(cfg_.n_layer_all, 0);
    if (const Value* v = f.find(p + "attention.recurrent_layers")) {
        if (std::holds_alternative<Array>(v->data)) {
            const Array& arr = v->array();
            const int esz = (arr.elem_type == ValueType::UINT32 || arr.elem_type == ValueType::INT32) ? 4 : 1;
            const int n = static_cast<int>(arr.raw.size() / esz);
            for (int il = 0; il < cfg_.n_layer_all && il < n; ++il) {
                cfg_.recurrent[il] = arr.raw[static_cast<size_t>(il) * esz] != 0 ? 1 : 0;
            }
        }
    } else {
        for (int il = 0; il < cfg_.n_layer; ++il) cfg_.recurrent[il] = ((il + 1) % 4 != 0) ? 1 : 0;
    }

    layers_.assign(cfg_.n_layer, Layer{});
    for (int il = 0; il < cfg_.n_layer; ++il) {
        const std::string b = "blk." + std::to_string(il) + ".";
        Layer& L = layers_[il];
        get(b + "hc_attn_norm.weight", L.hc_attn_norm, L.type_attn_norm);
        get(b + "hc_attn_down_inject.weight", L.hc_attn_down_inject, L.type_hc_down);
        get(b + "hc_attn_up.weight", L.hc_attn_up, L.type_hc_up);
        get(b + "hc_ffn_norm.weight", L.hc_ffn_norm, L.type_post_norm);
        get(b + "hc_ffn_down_inject.weight", L.hc_ffn_down_inject, L.type_hc_down);
        get(b + "hc_ffn_up.weight", L.hc_ffn_up, L.type_hc_up);
        get(b + "ffn_gate_inp.weight", L.ffn_gate_inp, L.type_gate_inp);
        get(b + "ffn_gate_inp_shexp.weight", L.ffn_gate_inp_shexp, L.type_gate_inp);
        get(b + "ffn_gate_shexp.weight", L.ffn_gate_shexp, L.type_gate_shexp);
        get(b + "ffn_up_shexp.weight", L.ffn_up_shexp, L.type_up_shexp);
        get(b + "ffn_down_shexp.weight", L.ffn_down_shexp, L.type_down_shexp);
        get(b + "ffn_gate_exps.weight", L.ffn_gate_exps, L.type_gate_exps);
        get(b + "ffn_up_exps.weight", L.ffn_up_exps, L.type_up_exps);
        get(b + "ffn_down_exps.weight", L.ffn_down_exps, L.type_down_exps);
        if (cfg_.recurrent[il]) {
            get(b + "attn_qkv_gate.weight", L.ssm_wqkv, L.type_wqkv);  // слитый: qkv (8192) + z (4096)
            L.ssm_wqkv_gate = nullptr;
            get(b + "ssm_beta_alpha.weight", L.ssm_beta_alpha, L.type_beta_alpha);  // слитый: beta(32)+alpha(32)
            get(b + "ssm_conv1d.weight", L.ssm_conv1d, L.type_attn_norm);
            get(b + "ssm_dt.bias", L.ssm_dt, L.type_attn_norm);
            get(b + "ssm_a", L.ssm_a, L.type_attn_norm);
            get(b + "ssm_norm.weight", L.ssm_norm, L.type_attn_norm);
            get(b + "ssm_out.weight", L.ssm_out, L.type_ssm_out);
            if (!L.ssm_wqkv || !L.ssm_beta_alpha || !L.ssm_conv1d || !L.ssm_out) {
                throw std::runtime_error("incomplete GDN layer " + std::to_string(il));
            }
        } else {
            get(b + "attn_q.weight", L.attn_q, L.type_q);
            get(b + "attn_k.weight", L.attn_k, L.type_k);
            get(b + "attn_v.weight", L.attn_v, L.type_v);
            get(b + "attn_output.weight", L.attn_output, L.type_o);
            get(b + "attn_q_norm.weight", L.attn_q_norm, L.type_attn_norm);
            get(b + "attn_k_norm.weight", L.attn_k_norm, L.type_attn_norm);
            get(b + "indexer.q_proj.weight", L.idx_q_proj, L.type_idx_proj);
            get(b + "indexer.k_proj.weight", L.idx_k_proj, L.type_idx_proj);
            get(b + "indexer.q_norm.weight", L.idx_q_norm, L.type_attn_norm);
            get(b + "indexer.k_norm.weight", L.idx_k_norm, L.type_idx_proj);
            if (!L.attn_q || !L.attn_k || !L.attn_v || !L.attn_output || !L.idx_q_proj || !L.idx_k_proj) {
                throw std::runtime_error("incomplete attention layer " + std::to_string(il));
            }
        }
        if (cfg_.is_ple_layer[il]) {
            get(b + "ple_key.weight", L.ple_key, L.type_q);
            get(b + "ple_value.weight", L.ple_value, L.type_o);
            get(b + "ple_norm_key.weight", L.ple_norm_key, L.type_attn_norm);
            get(b + "ple_norm_query.weight", L.ple_norm_query, L.type_attn_norm);
            get(b + "ple_norm_conv.weight", L.ple_norm_conv, L.type_attn_norm);
            get(b + "ple_conv1d.weight", L.ple_conv1d, L.type_ple_conv);
            if (!L.ple_key || !L.ple_value || !L.ple_conv1d) {
                throw std::runtime_error("incomplete PLE layer " + std::to_string(il));
            }
        }
    }
}

std::vector<float> Model::token_embd_row(int token) const {
    const int ne = cfg_.n_embd;
    const TypeTraits tr = gguf_type_traits(type_embd_);
    const size_t row_bytes = static_cast<size_t>(ne / tr.block) * tr.bytes;
    std::vector<float> x(ne);
    dequant_row(type_embd_, token_embd_ + static_cast<size_t>(token) * row_bytes, static_cast<uint64_t>(ne), x.data());
    return x;
}

// hc_mix: mixed[n_embd] = mean_s(xn_s * sigmoid(gate_s)); inject[hc] (если down_has_inject).
void Model::hc_mix(const float* res_hc, const uint8_t* w_norm, const uint8_t* w_down, bool down_has_inject,
                   const uint8_t* w_up, GgufType type_down, GgufType type_up, float* mixed, float* inject) const {
    const int ne = cfg_.n_embd;
    const int hc = cfg_.hc;
    const int hc_dim = hc * ne;
    const int lr = cfg_.hc_low_rank;
    std::vector<float> wn(hc_dim);
    load_f32(w_norm, GgufType::F32, hc_dim, wn.data());
    std::vector<float> xn(hc_dim);
    double ss;
    float sc;
    for (int s = 0; s < hc; ++s) {
        const float* src = res_hc + s * ne;
        ss = 0.0;
        for (int e = 0; e < ne; ++e) ss += static_cast<double>(src[e]) * src[e];
        sc = 1.0f / std::sqrt(static_cast<float>(ss / ne) + cfg_.rms_eps);
        float* dst = xn.data() + s * ne;
        for (int e = 0; e < ne; ++e) dst[e] = src[e] * sc * wn[s * ne + e];
    }
    const int rows_down = lr + (down_has_inject ? hc : 0);
    std::vector<float> lo_inject(rows_down);
    matvec(w_down, type_down, rows_down, hc_dim, xn.data(), lo_inject.data());
    const float inv_hc = 1.0f / static_cast<float>(hc);
    std::vector<float> lo(lr);
    for (int i = 0; i < rows_down; ++i) lo_inject[i] *= inv_hc;
    for (int i = 0; i < lr; ++i) lo[i] = silu(lo_inject[i]);
    if (inject) {
        for (int s = 0; s < hc; ++s) inject[s] = down_has_inject ? lo_inject[lr + s] : 0.0f;
    }
    std::vector<float> gate(hc_dim);
    matvec(w_up, type_up, hc_dim, lr, lo.data(), gate.data());
    for (int e = 0; e < ne; ++e) {
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) acc += xn[e + s * ne] * sigmoid(gate[e + s * ne]);
        mixed[e] = acc * inv_hc;
    }
}

void Model::hc_combine(float* res_hc, const float* block_out, const float* inject, int n_embd, int hc) {
    for (int s = 0; s < hc; ++s) {
        const float w = 2.0f * sigmoid(inject[s]);
        float* dst = res_hc + s * n_embd;
        for (int e = 0; e < n_embd; ++e) dst[e] += block_out[e] * w;
    }
}

std::vector<float> Model::gdn_layer_qwen4(int il, const float* h, Session& s) {
    const Layer& L = layers_[il];
    const int ne = cfg_.n_embd;
    const int d_state = cfg_.ssm_d_state;
    const int n_k_heads = cfg_.ssm_n_group;
    const int n_v_heads = cfg_.ssm_dt_rank;
    const int head_v_dim = cfg_.ssm_d_inner / n_v_heads;
    const int key_dim = d_state * n_k_heads;
    const int value_dim = head_v_dim * n_v_heads;
    const int conv_dim = key_dim * 2 + value_dim;
    const int K = cfg_.ssm_d_conv;

    // qkvz = matmul(attn_qkv_gate): первые conv_dim строк — qkv, остальные value_dim — z
    std::vector<float> qkvz(conv_dim + value_dim);
    matvec(L.ssm_wqkv, L.type_wqkv, conv_dim + value_dim, ne, h, qkvz.data());
    const float* qkv = qkvz.data();
    const float* z = qkvz.data() + conv_dim;

    // beta_alpha = matmul(ssm_beta_alpha): beta (n_v_heads) + alpha (n_v_heads)
    std::vector<float> ba(2 * n_v_heads);
    matvec(L.ssm_beta_alpha, L.type_beta_alpha, 2 * n_v_heads, ne, h, ba.data());
    std::vector<float> dt(n_v_heads), sa(n_v_heads), beta(n_v_heads), gate(n_v_heads);
    load_f32(L.ssm_dt, GgufType::F32, n_v_heads, dt.data());
    load_f32(L.ssm_a, GgufType::F32, n_v_heads, sa.data());
    for (int i = 0; i < n_v_heads; ++i) {
        beta[i] = sigmoid(ba[i]);
        gate[i] = softplus(ba[n_v_heads + i] + dt[i]) * sa[i];
    }

    const float* cw = reinterpret_cast<const float*>(L.ssm_conv1d);
    std::vector<float>& cstate = s.conv_state[il];
    std::vector<float> conv(conv_dim);
#pragma omp parallel for schedule(static) if (conv_dim >= 256)
    for (int c = 0; c < conv_dim; ++c) {
        float* hist = cstate.data() + static_cast<size_t>(c) * (K - 1);
        float win[8];
        for (int k = 0; k < K - 1; ++k) win[k] = hist[k];
        win[K - 1] = qkv[c];
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += win[k] * cw[static_cast<size_t>(c) * K + k];
        conv[c] = silu(acc);
        for (int k = 0; k < K - 1; ++k) hist[k] = win[k + 1];
    }
    auto l2norm_heads = [&](float* x, int heads) {
        for (int hh = 0; hh < heads; ++hh) {
            float* v = x + hh * d_state;
            double ss = 0.0;
            for (int i = 0; i < d_state; ++i) ss += static_cast<double>(v[i]) * v[i];
            const float sc = 1.0f / std::sqrt(static_cast<float>(ss) + cfg_.rms_eps);
            for (int i = 0; i < d_state; ++i) v[i] *= sc;
        }
    };
    float* q = conv.data();
    float* k = conv.data() + key_dim;
    float* v = conv.data() + 2 * key_dim;
    l2norm_heads(q, n_k_heads);
    l2norm_heads(k, n_k_heads);

    std::vector<float>& st = s.ssm_state[il];
    std::vector<float> core(value_dim);
    const float scale = 1.0f / std::sqrt(static_cast<float>(d_state));
#pragma omp parallel for schedule(static) if (n_v_heads >= 8)
    for (int hv = 0; hv < n_v_heads; ++hv) {
        const int kh = hv % n_k_heads;
        const float* kd = k + kh * d_state;
        const float* qd = q + kh * d_state;
        const float* vd = v + hv * head_v_dim;
        float* M = st.data() + static_cast<size_t>(hv) * d_state * head_v_dim;
        const float decay = std::exp(gate[hv]);
        const float b = beta[hv];
        for (int j = 0; j < head_v_dim; ++j) {
            float* row = M + static_cast<size_t>(j) * d_state;
            float dotk = 0.0f, dotq = 0.0f;
            for (int i = 0; i < d_state; ++i) row[i] *= decay;
            for (int i = 0; i < d_state; ++i) dotk += row[i] * kd[i];
            const float delta = (vd[j] - dotk) * b;
            for (int i = 0; i < d_state; ++i) row[i] += delta * kd[i];
            for (int i = 0; i < d_state; ++i) dotq += row[i] * qd[i];
            core[hv * head_v_dim + j] = dotq * scale;
        }
    }

    // qwen4exp: gated norm с sigmoid(z) (в отличие от silu в qwen35moe)
    std::vector<float> snorm(head_v_dim), final_out(value_dim);
    load_f32(L.ssm_norm, GgufType::F32, head_v_dim, snorm.data());
    for (int hv = 0; hv < n_v_heads; ++hv) {
        const float* c = core.data() + hv * head_v_dim;
        const float* zz = z + hv * head_v_dim;
        double ss = 0.0;
        for (int i = 0; i < head_v_dim; ++i) ss += static_cast<double>(c[i]) * c[i];
        const float sc = 1.0f / std::sqrt(static_cast<float>(ss / head_v_dim) + cfg_.rms_eps);
        for (int i = 0; i < head_v_dim; ++i) {
            final_out[hv * head_v_dim + i] = c[i] * sc * snorm[i] * sigmoid(zz[i]);
        }
    }
    std::vector<float> out(ne);
    matvec(L.ssm_out, L.type_ssm_out, ne, value_dim, final_out.data(), out.data());
    return out;
}

std::vector<float> Model::attn_layer_qwen4(int il, const float* cur, Session& s, int pos) {
    const Layer& L = layers_[il];
    const int ne = cfg_.n_embd;
    const int nh = cfg_.n_head, nkv = cfg_.n_head_kv;
    const int hd = cfg_.key_length;
    const int q_dim = nh * hd, kv_dim = nkv * hd;
    const int group = nh / nkv;
    const int idx_dim = cfg_.indexer_head_size;
    const int idx_h = cfg_.indexer_n_head;
    const int ratio = cfg_.compress_ratio[il] > 0 ? cfg_.compress_ratio[il] : 4;

    // --- QSA indexer: сырой k в кэш, пул по завершении блока (ratio токенов), скор пулов ---
    std::vector<float> k_raw(idx_dim);
    matvec(L.idx_k_proj, L.type_idx_proj, idx_dim, ne, cur, k_raw.data());
    auto& raw = s.idx_raw[il];
    raw.insert(raw.end(), k_raw.begin(), k_raw.end());
    auto& pool = s.idx_pool[il];
    const int n_tokens_now = pos + 1;
    std::vector<float> wn_idx(idx_dim);
    load_f32(L.idx_k_norm, GgufType::F32, idx_dim, wn_idx.data());
    if (n_tokens_now % ratio == 0) {
        std::vector<float> avg(idx_dim, 0.0f);
        for (int m = 0; m < ratio; ++m) {
            const float* rk = raw.data() + static_cast<size_t>(pos - (ratio - 1) + m) * idx_dim;
            for (int i = 0; i < idx_dim; ++i) avg[i] += rk[i];
        }
        double ss = 0.0;
        for (int i = 0; i < idx_dim; ++i) { avg[i] /= static_cast<float>(ratio); ss += static_cast<double>(avg[i]) * avg[i]; }
        const float sc = 1.0f / std::sqrt(static_cast<float>(ss / idx_dim) + cfg_.rms_eps);
        for (int i = 0; i < idx_dim; ++i) avg[i] *= sc * wn_idx[i];
        rope_partial(avg.data(), 1, idx_dim, cfg_.n_rot, pos - (ratio - 1), cfg_.rope_freq_base);
        pool.insert(pool.end(), avg.begin(), avg.end());
    }
    std::vector<float> iq(idx_h * idx_dim);
    matvec(L.idx_q_proj, L.type_idx_proj, idx_h * idx_dim, ne, cur, iq.data());
    load_f32(L.idx_q_norm, GgufType::F32, idx_dim, wn_idx.data());
    for (int hh = 0; hh < idx_h; ++hh) {
        float* v = iq.data() + hh * idx_dim;
        double ss = 0.0;
        for (int i = 0; i < idx_dim; ++i) ss += static_cast<double>(v[i]) * v[i];
        const float sc = 1.0f / std::sqrt(static_cast<float>(ss / idx_dim) + cfg_.rms_eps);
        for (int i = 0; i < idx_dim; ++i) v[i] *= sc * wn_idx[i];
    }
    rope_partial(iq.data(), idx_h, idx_dim, cfg_.n_rot, pos, cfg_.rope_freq_base);

    const int n_pool = static_cast<int>(pool.size() / idx_dim);
    const int n_top = std::min(n_pool, cfg_.indexer_top_k / ratio);
    std::vector<char> allowed(n_tokens_now, 0);
    // хвост неполного блока всегда виден
    for (int t = n_pool * ratio; t <= pos; ++t) allowed[t] = 1;
    if (n_top > 0) {
        std::vector<float> score(n_pool);
        const float iscale = 1.0f / std::sqrt(static_cast<float>(idx_dim));
        for (int p = 0; p < n_pool; ++p) {
            const float* pk = pool.data() + static_cast<size_t>(p) * idx_dim;
            float sc = 0.0f;
            for (int hh = 0; hh < idx_h; ++hh) {
                const float* qh = iq.data() + hh * idx_dim;
                float dot = 0.0f;
                for (int i = 0; i < idx_dim; ++i) dot += qh[i] * pk[i];
                if (dot > 0.0f) sc += dot;
            }
            score[p] = sc * iscale;
        }
        std::vector<int> idx(n_pool);
        for (int i = 0; i < n_pool; ++i) idx[i] = i;
        std::partial_sort(idx.begin(), idx.begin() + n_top, idx.end(), [&](int a, int b) {
            if (score[a] != score[b]) return score[a] > score[b];
            return a < b;
        });
        for (int i = 0; i < n_top; ++i) {
            const int p = idx[i];
            for (int m = 0; m < ratio; ++m) {
                const int cell = p * ratio + m;
                if (cell <= pos) allowed[cell] = 1;
            }
        }
    }

    // --- Q/K/V, нормы, частичный RoPE, внимание по разрешённым ячейкам ---
    std::vector<float> qfull(2 * q_dim);
    matvec(L.attn_q, L.type_q, 2 * q_dim, ne, cur, qfull.data());
    std::vector<float> k(kv_dim), v(kv_dim);
    matvec(L.attn_k, L.type_k, kv_dim, ne, cur, k.data());
    matvec(L.attn_v, L.type_v, kv_dim, ne, cur, v.data());
    std::vector<float> q(q_dim), gate(q_dim), wn(hd);
    load_f32(L.attn_q_norm, GgufType::F32, hd, wn.data());
    for (int hh = 0; hh < nh; ++hh) {
        const float* src = qfull.data() + hh * 2 * hd;
        float* dst = q.data() + hh * hd;
        float* gdst = gate.data() + hh * hd;
        double ss = 0.0;
        for (int i = 0; i < hd; ++i) ss += static_cast<double>(src[i]) * src[i];
        const float sc = 1.0f / std::sqrt(static_cast<float>(ss / hd) + cfg_.rms_eps);
        for (int i = 0; i < hd; ++i) { dst[i] = src[i] * sc * wn[i]; gdst[i] = src[hd + i]; }
    }
    load_f32(L.attn_k_norm, GgufType::F32, hd, wn.data());
    for (int hh = 0; hh < nkv; ++hh) {
        float* vk = k.data() + hh * hd;
        double ss = 0.0;
        for (int i = 0; i < hd; ++i) ss += static_cast<double>(vk[i]) * vk[i];
        const float sc = 1.0f / std::sqrt(static_cast<float>(ss / hd) + cfg_.rms_eps);
        for (int i = 0; i < hd; ++i) vk[i] *= sc * wn[i];
    }
    rope_partial(q.data(), nh, hd, cfg_.n_rot, pos, cfg_.rope_freq_base);
    rope_partial(k.data(), nkv, hd, cfg_.n_rot, pos, cfg_.rope_freq_base);

    auto& kc = s.k_cache[il];
    auto& vc = s.v_cache[il];
    kc.insert(kc.end(), k.begin(), k.end());
    vc.insert(vc.end(), v.begin(), v.end());
    const int npos = n_tokens_now;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> attn(q_dim), scores(npos);
    std::vector<int> cells;
    cells.reserve(npos);
    for (int t = 0; t < npos; ++t) if (allowed[t]) cells.push_back(t);
    for (int hh = 0; hh < nh; ++hh) {
        const int kvh = hh / group;
        const float* qh = q.data() + hh * hd;
        float maxs = -1e30f;
        for (size_t ci = 0; ci < cells.size(); ++ci) {
            const int t = cells[ci];
            const float* kt = kc.data() + static_cast<size_t>(t) * kv_dim + kvh * hd;
            float dot = 0.0f;
            for (int i = 0; i < hd; ++i) dot += qh[i] * kt[i];
            scores[ci] = dot * scale;
            if (scores[ci] > maxs) maxs = scores[ci];
        }
        float sum = 0.0f;
        for (size_t ci = 0; ci < cells.size(); ++ci) { scores[ci] = std::exp(scores[ci] - maxs); sum += scores[ci]; }
        float* oh = attn.data() + hh * hd;
        std::fill(oh, oh + hd, 0.0f);
        for (size_t ci = 0; ci < cells.size(); ++ci) {
            const float p = scores[ci] / sum;
            const float* vt = vc.data() + static_cast<size_t>(cells[ci]) * kv_dim + kvh * hd;
            for (int i = 0; i < hd; ++i) oh[i] += p * vt[i];
        }
    }
    for (int i = 0; i < q_dim; ++i) attn[i] *= sigmoid(gate[i]);
    std::vector<float> out(ne);
    matvec(L.attn_output, L.type_o, ne, q_dim, attn.data(), out.data());
    return out;
}

std::vector<float> Model::ple_embedding(Session& s, int token, int pos) const {
    const int n_heads = cfg_.ple_n_heads;
    const int dim = cfg_.ple_head_dim;
    const int eos = cfg_.ple_eos_token_id;
    const int n_gram = cfg_.ple_ngram_size;
    const int per_gram = cfg_.ple_heads_per_ngram;
    std::vector<int> ctx(n_gram);
    ctx[0] = token;
    bool cut = false;
    for (int sh = 1; sh < n_gram; ++sh) {
        const int pi = pos - sh;
        const int t = (pi >= 0 && pi < static_cast<int>(s.tokens.size())) ? s.tokens[pi] : -1;
        cut = cut || (t < 0) || (t == eos);
        ctx[sh] = cut ? eos : t;
    }
    std::vector<float> emb(n_heads * dim);
    const TypeTraits tr = gguf_type_traits(type_ple_table_);
    const size_t row_bytes = static_cast<size_t>(dim / tr.block) * tr.bytes;
    for (int n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(static_cast<int64_t>(ctx[0])) * cfg_.ple_layer_mult64[0];
        for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(static_cast<int64_t>(ctx[j])) * cfg_.ple_layer_mult64[j];
        const int base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int hi = base + g;
            if (hi >= n_heads) break;
            const uint64_t vs = cfg_.ple_head_vocab_sizes[hi];
            const int64_t row = static_cast<int64_t>(mixed % vs + cfg_.ple_head_offsets[hi]);
            dequant_row(type_ple_table_, ple_table_ + static_cast<size_t>(row) * row_bytes,
                        static_cast<uint64_t>(dim), emb.data() + hi * dim);
        }
    }
    return emb;
}

void Model::ple_layer(int il, const float* emb, float* res_hc, Session& s, int pos) const {
    const Layer& L = layers_[il];
    const int ne = cfg_.n_embd;
    const int hc = cfg_.hc;
    const int hc_dim = hc * ne;
    const int ple_heads = cfg_.ple_n_heads;
    const int pdim = cfg_.ple_head_dim;
    (void)ple_heads; (void)pdim;

    std::vector<float> key(hc_dim), value(ne);
    matvec(L.ple_key, L.type_q, hc_dim, ne, emb, key.data());
    matvec(L.ple_value, L.type_o, ne, ne, emb, value.data());

    auto grouped_norm = [&](const float* x, const uint8_t* w, float* out) {
        std::vector<float> wf(hc_dim);
        load_f32(w, GgufType::F32, hc_dim, wf.data());
        for (int st = 0; st < hc; ++st) {
            const float* src = x + st * ne;
            double ss = 0.0;
            for (int e = 0; e < ne; ++e) ss += static_cast<double>(src[e]) * src[e];
            const float sc = 1.0f / std::sqrt(static_cast<float>(ss / ne) + cfg_.rms_eps);
            float* dst = out + st * ne;
            for (int e = 0; e < ne; ++e) dst[e] = src[e] * sc * wf[st * ne + e];
        }
    };
    std::vector<float> kn(hc_dim), qn(hc_dim);
    grouped_norm(key.data(), L.ple_norm_key, kn.data());
    grouped_norm(res_hc, L.ple_norm_query, qn.data());

    std::vector<float> gate(hc), gated(hc_dim), normed(hc_dim);
    const float inv_s = 1.0f / std::sqrt(static_cast<float>(ne));
    for (int st = 0; st < hc; ++st) {
        double dot = 0.0;
        for (int e = 0; e < ne; ++e) dot += static_cast<double>(kn[st * ne + e]) * qn[st * ne + e];
        const float sv = static_cast<float>(dot) * inv_s;
        const float mag = std::sqrt(std::max(std::fabs(sv), 1e-6f));
        gate[st] = sv == 0.0f ? 0.5f : sigmoid(signf(sv) * mag);
        for (int e = 0; e < ne; ++e) gated[st * ne + e] = value[e] * gate[st];
    }
    grouped_norm(gated.data(), L.ple_norm_conv, normed.data());

    // depthwise causal conv с dilation = ngram_size, kernel = ple_conv_kernel; история (K-1)*dil токенов
    const int K = cfg_.ple_conv_kernel;
    const int dil = cfg_.ple_ngram_size;
    const int hist = (K - 1) * dil;
    std::vector<float> cw(static_cast<size_t>(K) * hc_dim);
    dequant_row(L.type_ple_conv, L.ple_conv1d, static_cast<uint64_t>(K) * hc_dim, cw.data());
    std::vector<float>& st = s.ple_state[il];
    std::vector<float> conv_out(hc_dim);
#pragma omp parallel for schedule(static) if (hc_dim >= 256)
    for (int c = 0; c < hc_dim; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            const int t_off = (K - 1 - k) * dil;  // сколько токенов назад
            const float x = (t_off == 0) ? normed[c] : st[static_cast<size_t>(hist - t_off) * hc_dim + c];
            acc += cw[static_cast<size_t>(c) * K + k] * x;
        }
        conv_out[c] = silu(acc);
    }
    // сдвиг истории на 1 токен и запись текущего normed
    if (hist > 1) std::memmove(st.data(), st.data() + hc_dim, static_cast<size_t>(hist - 1) * hc_dim * sizeof(float));
    std::memcpy(st.data() + static_cast<size_t>(hist - 1) * hc_dim, normed.data(), static_cast<size_t>(hc_dim) * sizeof(float));
    for (int i = 0; i < hc_dim; ++i) res_hc[i] += gated[i] + conv_out[i];
    (void)pos;
}

std::vector<float> Model::step_qwen4exp(Session& s, int token) {
    const int ne = cfg_.n_embd;
    const int hc = cfg_.hc;
    const int pos = s.pos;
    std::vector<float> x = token_embd_row(token);
    std::vector<float> res(static_cast<size_t>(hc) * ne);
    for (int st = 0; st < hc; ++st) std::memcpy(res.data() + st * ne, x.data(), static_cast<size_t>(ne) * sizeof(float));
    std::vector<float> ple_emb;
    std::vector<float> mixed(ne), inject(hc);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        const Layer& L = layers_[il];
        if (cfg_.is_ple_layer[il]) {
            if (ple_emb.empty()) ple_emb = ple_embedding(s, token, pos);
            ple_layer(il, ple_emb.data(), res.data(), s, pos);
        }
        hc_mix(res.data(), L.hc_attn_norm, L.hc_attn_down_inject, true, L.hc_attn_up, L.type_hc_down, L.type_hc_up,
               mixed.data(), inject.data());
        std::vector<float> cur = cfg_.recurrent[il] ? gdn_layer_qwen4(il, mixed.data(), s)
                                                     : attn_layer_qwen4(il, mixed.data(), s, pos);
        hc_combine(res.data(), cur.data(), inject.data(), ne, hc);

        hc_mix(res.data(), L.hc_ffn_norm, L.hc_ffn_down_inject, true, L.hc_ffn_up, L.type_hc_down, L.type_hc_up,
               mixed.data(), inject.data());
        std::vector<float> ffn = moe_ffn(il, mixed.data());
        hc_combine(res.data(), ffn.data(), inject.data(), ne, hc);
    }
    hc_mix(res.data(), out_hc_norm_, out_hc_down_, false, out_hc_up_, type_out_hc_down_, type_out_hc_up_,
           mixed.data(), nullptr);
    s.pos = pos + 1;
    s.tokens.push_back(token);
    std::vector<float> logits(cfg_.vocab);
    matvec(output_, type_output_, cfg_.vocab, ne, mixed.data(), logits.data());
    return logits;
}

}  // namespace zeus
