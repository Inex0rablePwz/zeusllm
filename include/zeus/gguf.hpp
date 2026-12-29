// ZeusLLM — GGUF-ридер (v1–v3), без внешних зависимостей.
// Формат GGUF — открытый стандарт; реализация для ZeusLLM.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace zeus {

enum class ValueType : uint32_t {
    UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3, UINT32 = 4, INT32 = 5, FLOAT32 = 6,
    BOOL = 7, STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11, FLOAT64 = 12,
};

enum class GgufType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20,
    IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, I8 = 24, I16 = 25, I32 = 26, I64 = 27,
    F64 = 28, IQ1_M = 29, BF16 = 30, TQ1_0 = 34, TQ2_0 = 35, Q2_0 = 42, UNKNOWN = 0xFFFFFFFFu,
};

struct Array {
    ValueType elem_type = ValueType::UINT8;
    std::vector<uint8_t> raw;   // сериализованные элементы (для скалярных типов)
    std::vector<std::string> strings;  // если elem_type == STRING
    uint64_t count() const { return elem_type == ValueType::STRING ? strings.size() : raw.size(); }
};

struct Value {
    ValueType type = ValueType::UINT8;
    std::variant<uint64_t, int64_t, double, bool, std::string, Array> data;

    template <typename T> T as() const { return std::get<T>(data); }
    uint64_t u64() const {
        if (type == ValueType::UINT64) return std::get<uint64_t>(data);
        if (type == ValueType::INT64) return static_cast<uint64_t>(std::get<int64_t>(data));
        if (type == ValueType::UINT32) return static_cast<uint64_t>(std::get<uint64_t>(data) & 0xFFFFFFFFull);
        if (type == ValueType::INT32) return static_cast<uint64_t>(static_cast<int32_t>(std::get<int64_t>(data)));
        if (type == ValueType::FLOAT32 || type == ValueType::FLOAT64)
            return static_cast<uint64_t>(std::get<double>(data));
        throw std::runtime_error("value is not numeric");
    }
    double as_double() const {
        if (std::holds_alternative<double>(data)) return std::get<double>(data);
        if (std::holds_alternative<uint64_t>(data)) return static_cast<double>(std::get<uint64_t>(data));
        if (std::holds_alternative<int64_t>(data)) return static_cast<double>(std::get<int64_t>(data));
        throw std::runtime_error("value is not a number");
    }
    const std::string& str() const { return std::get<std::string>(data); }
    const Array& array() const { return std::get<Array>(data); }
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;   // в порядке GGUF (ne[0] — быстрая ось)
    GgufType type = GgufType::UNKNOWN;
    uint32_t type_raw = 0;
    uint64_t offset = 0;          // относительно начала data-секции
    uint64_t n_elements = 0;
    uint64_t n_bytes = 0;         // 0, если тип неизвестен

    uint64_t rows() const { return dims.size() > 1 ? dims[1] : 1; }
    uint64_t cols() const { return dims.empty() ? 0 : dims[0]; }
};

struct TypeTraits {
    const char* name;
    uint32_t block;   // элементов в блоке (0 — неизвестный/переменный тип)
    uint32_t bytes;   // байт в блоке
};

TypeTraits gguf_type_traits(GgufType t);
TypeTraits gguf_type_traits_raw(uint32_t t);

class GgufFile {
public:
    // Открывает и маппит шард; бросает std::runtime_error при ошибке формата.
    explicit GgufFile(const std::string& path);
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    uint32_t version() const { return version_; }
    uint64_t data_offset() const { return data_offset_; }
    const std::vector<std::pair<std::string, Value>>& kv() const { return kv_; }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }

    bool has(const std::string& key) const;
    const Value& get(const std::string& key) const;
    const Value* find(const std::string& key) const;
    std::string get_string(const std::string& key, const std::string& def = "") const;
    uint64_t get_u64(const std::string& key, uint64_t def = 0) const;
    double get_double(const std::string& key, double def = 0.0) const;

    // Указатель на данные тензора (в mmap) и их размер.
    const uint8_t* tensor_data(const TensorInfo& t) const;
    uint64_t file_size() const { return file_size_; }
    const std::string& path() const { return path_; }

    // Шарды одного сплита: main + все последующие *_0000N-of-0000M.gguf.
    static std::vector<std::unique_ptr<GgufFile>> open_split(const std::string& first_shard);

private:
    void parse();

    std::string path_;
    int fd_ = -1;
    const uint8_t* map_ = nullptr;
    uint64_t file_size_ = 0;
    uint32_t version_ = 0;
    uint64_t data_offset_ = 0;
    std::vector<std::pair<std::string, Value>> kv_;
    std::map<std::string, size_t> kv_index_;
    std::vector<TensorInfo> tensors_;
};

}  // namespace zeus
