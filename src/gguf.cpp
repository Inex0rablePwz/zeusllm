#include "zeus/gguf.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>

namespace zeus {

namespace {

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;

    void need(size_t n) const {
        if (static_cast<size_t>(end - p) < n) throw std::runtime_error("GGUF: truncated file");
    }
    template <typename T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string read_string() {
        uint64_t n = read<uint64_t>();
        need(n);
        std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
        p += n;
        return s;
    }
};

// Размер одного скалярного элемента GGUF-значения (для массивов).
size_t scalar_size(ValueType t) {
    switch (t) {
        case ValueType::UINT8: case ValueType::INT8: case ValueType::BOOL: return 1;
        case ValueType::UINT16: case ValueType::INT16: return 2;
        case ValueType::UINT32: case ValueType::INT32: case ValueType::FLOAT32: return 4;
        case ValueType::UINT64: case ValueType::INT64: case ValueType::FLOAT64: return 8;
        default: return 0;
    }
}

Value read_value(Cursor& c, ValueType t);

Value read_scalar(Cursor& c, ValueType t, uint64_t* u64out = nullptr, int64_t* i64out = nullptr,
                  double* dblout = nullptr) {
    Value v;
    v.type = t;
    switch (t) {
        case ValueType::UINT8: { uint8_t x = c.read<uint8_t>(); v.data = uint64_t(x); if (u64out) *u64out = x; break; }
        case ValueType::INT8: { int8_t x = c.read<int8_t>(); v.data = int64_t(x); if (i64out) *i64out = x; break; }
        case ValueType::UINT16: { uint16_t x = c.read<uint16_t>(); v.data = uint64_t(x); if (u64out) *u64out = x; break; }
        case ValueType::INT16: { int16_t x = c.read<int16_t>(); v.data = int64_t(x); if (i64out) *i64out = x; break; }
        case ValueType::UINT32: { uint32_t x = c.read<uint32_t>(); v.data = uint64_t(x); if (u64out) *u64out = x; break; }
        case ValueType::INT32: { int32_t x = c.read<int32_t>(); v.data = int64_t(x); if (i64out) *i64out = x; break; }
        case ValueType::FLOAT32: { float x = c.read<float>(); v.data = double(x); if (dblout) *dblout = x; if (u64out) *u64out = static_cast<uint64_t>(x); break; }
        case ValueType::BOOL: { uint8_t x = c.read<uint8_t>(); v.data = (x != 0); if (u64out) *u64out = x ? 1 : 0; break; }
        case ValueType::UINT64: { uint64_t x = c.read<uint64_t>(); v.data = x; if (u64out) *u64out = x; break; }
        case ValueType::INT64: { int64_t x = c.read<int64_t>(); v.data = x; if (i64out) *i64out = x; break; }
        case ValueType::FLOAT64: { double x = c.read<double>(); v.data = x; if (dblout) *dblout = x; if (u64out) *u64out = static_cast<uint64_t>(x); break; }
        default: throw std::runtime_error("GGUF: unsupported scalar value type");
    }
    return v;
}

Value read_value(Cursor& c, ValueType t) {
    if (t == ValueType::STRING) {
        Value v;
        v.type = t;
        v.data = c.read_string();
        return v;
    }
    if (t == ValueType::ARRAY) {
        Value v;
        v.type = t;
        Array a;
        a.elem_type = static_cast<ValueType>(c.read<uint32_t>());
        uint64_t n = c.read<uint64_t>();
        if (a.elem_type == ValueType::STRING) {
            if (n > (1ull << 32)) throw std::runtime_error("GGUF: absurd array length");
            a.strings.reserve(static_cast<size_t>(n));
            for (uint64_t i = 0; i < n; ++i) a.strings.push_back(c.read_string());
        } else if (a.elem_type == ValueType::ARRAY) {
            throw std::runtime_error("GGUF: nested arrays are not supported");
        } else {
            size_t es = scalar_size(a.elem_type);
            if (es == 0) throw std::runtime_error("GGUF: unsupported array element type");
            if (n > (1ull << 32)) throw std::runtime_error("GGUF: absurd array length");
            c.need(static_cast<size_t>(n) * es);
            a.raw.assign(c.p, c.p + static_cast<size_t>(n) * es);
            c.p += static_cast<size_t>(n) * es;
        }
        v.data = std::move(a);
        return v;
    }
    return read_scalar(c, t);
}

std::string shard_pattern(const std::string& path, int index) {
    // ...-00001-of-00002.gguf -> ...-0000N-of-0000M.gguf
    const std::string marker = "-of-";
    const size_t of = path.rfind(marker);
    if (of == std::string::npos || of < 6) return {};
    if (path.size() != of + 4 + 5 + 5) return {};
    const size_t dash = of - 6;
    if (path[dash] != '-') return {};
    for (size_t i = dash + 1; i < dash + 6; ++i) if (path[i] < '0' || path[i] > '9') return {};
    for (size_t i = of + 4; i < of + 9; ++i) if (path[i] < '0' || path[i] > '9') return {};
    if (path.compare(of + 9, 5, ".gguf") != 0) return {};
    std::string prefix = path.substr(0, dash);
    std::string total = path.substr(of + 4, 5);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "-%05d-of-%s.gguf", index, total.c_str());
    return prefix + buf;
}

}  // namespace

TypeTraits gguf_type_traits(GgufType t) { return gguf_type_traits_raw(static_cast<uint32_t>(t)); }

TypeTraits gguf_type_traits_raw(uint32_t t) {
    switch (t) {
        case 0: return {"F32", 1, 4};
        case 1: return {"F16", 1, 2};
        case 2: return {"Q4_0", 32, 18};
        case 3: return {"Q4_1", 32, 20};
        case 6: return {"Q5_0", 32, 22};
        case 7: return {"Q5_1", 32, 24};
        case 8: return {"Q8_0", 32, 34};
        case 9: return {"Q8_1", 32, 36};
        case 10: return {"Q2_K", 256, 84};
        case 11: return {"Q3_K", 256, 110};
        case 12: return {"Q4_K", 256, 144};
        case 13: return {"Q5_K", 256, 176};
        case 14: return {"Q6_K", 256, 210};
        case 15: return {"Q8_K", 256, 292};
        case 16: return {"IQ2_XXS", 256, 66};
        case 17: return {"IQ2_XS", 256, 74};
        case 18: return {"IQ3_XXS", 256, 98};
        case 19: return {"IQ1_S", 256, 50};
        case 20: return {"IQ4_NL", 32, 18};
        case 21: return {"IQ3_S", 256, 110};
        case 22: return {"IQ2_S", 256, 82};
        case 23: return {"IQ4_XS", 256, 136};
        case 24: return {"I8", 1, 1};
        case 25: return {"I16", 1, 2};
        case 26: return {"I32", 1, 4};
        case 27: return {"I64", 1, 8};
        case 28: return {"F64", 1, 8};
        case 29: return {"IQ1_M", 256, 56};
        case 30: return {"BF16", 1, 2};
        case 34: return {"TQ1_0", 256, 54};
        case 35: return {"TQ2_0", 256, 66};
        case 42: return {"Q2_0", 64, 18};
        default: return {"UNKNOWN", 0, 0};
    }
}

GgufFile::GgufFile(const std::string& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("GGUF: cannot open " + path);
    struct stat st{};
    if (::fstat(fd_, &st) != 0) { ::close(fd_); fd_ = -1; throw std::runtime_error("GGUF: fstat failed"); }
    file_size_ = static_cast<uint64_t>(st.st_size);
    if (file_size_ < 24) { ::close(fd_); fd_ = -1; throw std::runtime_error("GGUF: file too small"); }
    void* m = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) { ::close(fd_); fd_ = -1; throw std::runtime_error("GGUF: mmap failed"); }
    map_ = static_cast<const uint8_t*>(m);
    try {
        parse();
    } catch (...) {
        ::munmap(const_cast<uint8_t*>(map_), file_size_);
        ::close(fd_);
        fd_ = -1;
        map_ = nullptr;
        throw;
    }
}

GgufFile::~GgufFile() {
    if (map_) ::munmap(const_cast<uint8_t*>(map_), file_size_);
    if (fd_ >= 0) ::close(fd_);
}

void GgufFile::parse() {
    Cursor c{map_, map_ + file_size_};
    char magic[4];
    c.need(4);
    std::memcpy(magic, c.p, 4);
    c.p += 4;
    if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("GGUF: bad magic");
    version_ = c.read<uint32_t>();
    if (version_ < 1 || version_ > 3) throw std::runtime_error("GGUF: unsupported version " + std::to_string(version_));
    uint64_t n_tensors = c.read<uint64_t>();
    uint64_t n_kv = c.read<uint64_t>();

    kv_.reserve(static_cast<size_t>(std::min<uint64_t>(n_kv, 1u << 20)));
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.read_string();
        ValueType t = static_cast<ValueType>(c.read<uint32_t>());
        Value v = read_value(c, t);
        kv_index_[key] = kv_.size();
        kv_.emplace_back(std::move(key), std::move(v));
    }

    uint64_t align = 32;
    if (const Value* a = find("general.alignment")) align = a->u64();
    if (align == 0 || (align & (align - 1)) != 0) throw std::runtime_error("GGUF: bad alignment");

    tensors_.reserve(static_cast<size_t>(std::min<uint64_t>(n_tensors, 1u << 20)));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
        t.name = c.read_string();
        uint32_t nd = c.read<uint32_t>();
        if (nd > 8) throw std::runtime_error("GGUF: tensor with too many dimensions");
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) t.dims[d] = c.read<uint64_t>();
        t.type_raw = c.read<uint32_t>();
        t.type = static_cast<GgufType>(t.type_raw);
        t.offset = c.read<uint64_t>();
        t.n_elements = 1;
        for (uint64_t d : t.dims) t.n_elements *= d;
        TypeTraits tr = gguf_type_traits_raw(t.type_raw);
        if (tr.block > 0 && t.n_elements % tr.block == 0) {
            t.n_bytes = (t.n_elements / tr.block) * tr.bytes;
        } else {
            t.n_bytes = 0;  // неизвестный тип или несовместимая размерность
        }
        tensors_.push_back(std::move(t));
    }

    uint64_t pos = static_cast<uint64_t>(c.p - map_);
    data_offset_ = (pos + align - 1) / align * align;
    if (data_offset_ > file_size_) throw std::runtime_error("GGUF: data offset past end of file");

    // Валидация: хотя бы старт каждого известного тензора должен лежать в файле.
    for (const auto& t : tensors_) {
        if (t.n_bytes > 0 && (t.offset > file_size_ - data_offset_ ||
                              t.n_bytes > file_size_ - data_offset_ - t.offset)) {
            throw std::runtime_error("GGUF: tensor '" + t.name + "' out of file bounds");
        }
    }
}

bool GgufFile::has(const std::string& key) const { return kv_index_.count(key) != 0; }

const Value* GgufFile::find(const std::string& key) const {
    auto it = kv_index_.find(key);
    return it == kv_index_.end() ? nullptr : &kv_[it->second].second;
}

const Value& GgufFile::get(const std::string& key) const {
    const Value* v = find(key);
    if (!v) throw std::runtime_error("GGUF: key not found: " + key);
    return *v;
}

std::string GgufFile::get_string(const std::string& key, const std::string& def) const {
    const Value* v = find(key);
    return (v && v->type == ValueType::STRING) ? v->str() : def;
}

uint64_t GgufFile::get_u64(const std::string& key, uint64_t def) const {
    const Value* v = find(key);
    if (!v) return def;
    try { return v->u64(); } catch (...) { return def; }
}

double GgufFile::get_double(const std::string& key, double def) const {
    const Value* v = find(key);
    if (!v) return def;
    try { return v->as_double(); } catch (...) { return def; }
}

const uint8_t* GgufFile::tensor_data(const TensorInfo& t) const {
    if (t.n_bytes == 0) throw std::runtime_error("GGUF: unknown size of tensor '" + t.name + "'");
    return map_ + data_offset_ + t.offset;
}

std::vector<std::unique_ptr<GgufFile>> GgufFile::open_split(const std::string& first) {
    std::vector<std::unique_ptr<GgufFile>> out;
    out.push_back(std::make_unique<GgufFile>(first));
    // Определяем total по имени первого шарда: ...-NNNNN-of-MMMMM.gguf (ищем маркер "-of-").
    const size_t of = first.rfind("-of-");
    if (of != std::string::npos && first.size() == of + 4 + 5 + 5) {
        const int total = std::atoi(first.substr(of + 4, 5).c_str());
        for (int i = 2; i <= total; ++i) {
            std::string p = shard_pattern(first, i);
            if (p.empty() || !std::filesystem::exists(p)) break;
            out.push_back(std::make_unique<GgufFile>(p));
        }
    }
    return out;
}

}  // namespace zeus
