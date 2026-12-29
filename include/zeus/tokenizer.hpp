// ZeusLLM — GPT-2/Qwen-style BPE-токенизатор, читающий словарь из GGUF.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace zeus {

class GgufFile;

class Tokenizer {
public:
    struct SpecialIds {
        int bos = -1, eos = -1, unk = -1, pad = -1;
    };

    // Строит токенизатор из GgufFile (tokenizer.ggml.*). Бросает std::runtime_error, если словаря нет.
    explicit Tokenizer(const GgufFile& f);
    // Пустой токенизатор для юнит-тестов (add_token/add_merge).
    Tokenizer();

    // Кодирование сырого текста (без добавления спецтокенов, спецтекст не матчится).
    std::vector<int> encode(const std::string& text) const;
    // Кодирование текста с распознаванием спецтокенов вида <|...|> (как HF tokenizers).
    std::vector<int> encode_special(const std::string& text) const;
    // Декодирование id -> сырые байты UTF-8 (без спецтокенов).
    std::string decode(const std::vector<int>& ids) const;
    std::string decode_one(int id) const;

    int vocab_size() const { return static_cast<int>(id_to_token_.size()); }
    bool has_token(const std::string& piece) const { return token_to_id_.count(piece) != 0; }
    int token_id(const std::string& piece) const;

    const std::string& pre_type() const { return pre_; }
    const SpecialIds& special() const { return special_; }

    // Для тестов/ручного построения словаря: piece — в byte-level unicode-виде.
    void add_token(const std::string& piece, int id = -1);
    void add_merge(const std::string& a, const std::string& b, int rank);

private:
    struct Merge {
        int a, b;  // индексы
        int rank;
        int result;  // id токена ab, -1 если нет
    };

    std::string byte_encode(const std::string& raw) const;
    std::string byte_decode(const std::string& piece) const;
    std::vector<std::string> pretokenize(const std::string& text) const;
    std::vector<int> bpe_piece(const std::string& piece) const;
    void Merges_Add(int a, int b, int rank, int result);
    void init_byte_tables();

    std::string pre_;
    SpecialIds special_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int> token_to_id_;
    std::unordered_map<std::string, int> symbol_to_id_;
    std::unordered_map<uint64_t, int> pair_rank_;   // (a<<32|b) -> rank
    std::unordered_map<uint64_t, int> pair_result_; // (a<<32|b) -> id результата
    std::unordered_map<std::string, int> special_map_;
    std::vector<Merge> merges_;
    std::vector<uint8_t> is_special_;
    std::unordered_map<std::string, std::string> byte_to_uni_;
    std::unordered_map<uint32_t, uint8_t> uni_to_byte_;
};

}  // namespace zeus
