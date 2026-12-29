#include "zeus/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "zeus/gguf.hpp"

namespace zeus {

namespace {

// GPT-2 byte-level unicode отображение (общеизвестная схема).
const int32_t* byte_to_cp_table() {
    static int32_t table[256];
    static bool init = false;
    if (!init) {
        int n = 0;
        auto in_range = [](int b) {
            return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        };
        for (int b = 0; b < 256; ++b)
            if (in_range(b)) table[b] = b;
        for (int b = 0; b < 256; ++b)
            if (!in_range(b)) { table[b] = 256 + n; ++n; }
        init = true;
    }
    return table;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::vector<uint32_t> utf8_codepoints(const std::string& s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        uint32_t cp;
        int len;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        else { cp = 0xFFFD; len = 1; }
        if (i + len > s.size()) { cp = 0xFFFD; len = 1; }
        for (int k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<uint8_t>(s[i + k]) & 0x3F);
        out.push_back(cp);
        i += len;
    }
    return out;
}

inline bool is_space_cp(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' ||
           c == 0x00A0 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
           c == 0x202F || c == 0x205F || c == 0x3000;
}
inline bool is_newline_cp(uint32_t c) { return c == '\n' || c == '\r' || c == 0x2028 || c == 0x2029; }
inline bool is_digit_cp(uint32_t c) {
    return (c >= '0' && c <= '9') || (c >= 0x0660 && c <= 0x0669) || (c >= 0x06F0 && c <= 0x06F9) ||
           (c >= 0xFF10 && c <= 0xFF19);
}
inline bool is_mark_cp(uint32_t c) {
    // Приближение \p{M} (non-spacing/enclosing combining marks).
    return (c >= 0x0300 && c <= 0x036F) || (c >= 0x0483 && c <= 0x0489) ||
           (c >= 0x0591 && c <= 0x05BD) || c == 0x05BF || (c >= 0x05C1 && c <= 0x05C2) ||
           (c >= 0x064B && c <= 0x065F) || (c >= 0x0670 && c <= 0x0670) ||
           (c >= 0x1AB0 && c <= 0x1AFF) || (c >= 0x1DC0 && c <= 0x1DFF) ||
           (c >= 0x20D0 && c <= 0x20FF) || (c >= 0xFE20 && c <= 0xFE2F);
}
inline bool is_letter_cp(uint32_t c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return true;
    if (c < 0x80) return false;
    // Приближение \p{L} (плюс \p{M}): латиница с диакритикой, греческий, кириллица, армянский, иврит,
    // арабица, деванагари, хангыль, кана, CJK, полноширинные латинские буквы.
    if (is_mark_cp(c)) return true;
    if (c >= 0x00C0 && c <= 0x024F) return true;
    if (c >= 0x0370 && c <= 0x052F) return true;
    if (c >= 0x0530 && c <= 0x058F) return true;
    if (c >= 0x0590 && c <= 0x05FF) return true;
    if (c >= 0x0600 && c <= 0x06FF) return true;
    if (c >= 0x0900 && c <= 0x097F) return true;
    if (c >= 0x0E00 && c <= 0x0E7F) return true;
    if (c >= 0x1E00 && c <= 0x1EFF) return true;
    if (c >= 0x2E80 && c <= 0x9FFF) return true;
    if (c >= 0xAC00 && c <= 0xD7AF) return true;
    if (c >= 0xF900 && c <= 0xFAFF) return true;
    if (c >= 0xFF21 && c <= 0xFF3A) return true;
    if (c >= 0xFF41 && c <= 0xFF5A) return true;
    return false;
}

inline bool in_byte_span(size_t byte_pos, const std::vector<uint32_t>& cps, const std::vector<size_t>& offs,
                         size_t ptr) {
    (void)byte_pos; (void)cps; (void)offs; (void)ptr;
    return true;
}

uint64_t pair_key(int a, int b) { return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b); }

}  // namespace

void Tokenizer::init_byte_tables() {
    const int32_t* bt = byte_to_cp_table();
    for (int b = 0; b < 256; ++b) {
        std::string u;
        append_utf8(u, static_cast<uint32_t>(bt[b]));
        byte_to_uni_[u] = std::string(1, static_cast<char>(b));
        uni_to_byte_[static_cast<uint32_t>(bt[b])] = static_cast<uint8_t>(b);
    }
}

Tokenizer::Tokenizer() { init_byte_tables(); }

Tokenizer::Tokenizer(const GgufFile& f) {
    init_byte_tables();

    std::string model = f.get_string("tokenizer.ggml.model", "");
    if (model.empty()) throw std::runtime_error("Tokenizer: no tokenizer.ggml.model (not a tokenizer GGUF?)");
    if (model != "gpt2" && model != "llama" && model != "qwen2")
        throw std::runtime_error("Tokenizer: unsupported model '" + model + "'");
    pre_ = f.get_string("tokenizer.ggml.pre", "");

    const Value* tokens = f.find("tokenizer.ggml.tokens");
    if (!tokens || tokens->type != ValueType::ARRAY || tokens->array().elem_type != ValueType::STRING)
        throw std::runtime_error("Tokenizer: tokenizer.ggml.tokens missing");
    const auto& tv = tokens->array().strings;
    id_to_token_.resize(tv.size());
    is_special_.assign(tv.size(), 0);
    for (size_t i = 0; i < tv.size(); ++i) {
        id_to_token_[i] = tv[i];
        token_to_id_.emplace(tv[i], static_cast<int>(i));
        symbol_to_id_.emplace(tv[i], static_cast<int>(i));
    }

    if (const Value* tt = f.find("tokenizer.ggml.token_type");
        tt && tt->type == ValueType::ARRAY && tt->array().elem_type == ValueType::INT32) {
        const auto& raw = tt->array().raw;
        size_t n = raw.size() / 4;
        for (size_t i = 0; i < n && i < is_special_.size(); ++i) {
            int32_t t;
            std::memcpy(&t, raw.data() + i * 4, 4);
            // 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte
            is_special_[i] = (t == 2 || t == 3 || t == 4 || t == 5) ? 1 : 0;
        }
    }
    for (size_t i = 0; i < id_to_token_.size() && i < is_special_.size(); ++i)
        if (is_special_[i]) special_map_.emplace(id_to_token_[i], static_cast<int>(i));

    if (const Value* merges = f.find("tokenizer.ggml.merges");
        merges && merges->type == ValueType::ARRAY && merges->array().elem_type == ValueType::STRING) {
        int rank = 0;
        for (const std::string& m : merges->array().strings) {
            size_t sp = m.find(' ');
            if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size()) continue;
            std::string a = m.substr(0, sp), b = m.substr(sp + 1);
            auto ia = symbol_to_id_.find(a), ib = symbol_to_id_.find(b);
            if (ia == symbol_to_id_.end() || ib == symbol_to_id_.end()) continue;
            std::string ab = a + b;
            auto iab = symbol_to_id_.find(ab);
            if (iab == symbol_to_id_.end()) continue;
            Merges_Add(ia->second, ib->second, rank++, iab->second);
        }
    }

    special_.bos = static_cast<int>(f.get_u64("tokenizer.ggml.bos_token_id", ~0ull));
    auto to_id = [](uint64_t v) { return v == ~0ull ? -1 : static_cast<int>(v); };
    special_.bos = to_id(f.get_u64("tokenizer.ggml.bos_token_id", ~0ull));
    special_.eos = to_id(f.get_u64("tokenizer.ggml.eos_token_id", ~0ull));
    special_.unk = to_id(f.get_u64("tokenizer.ggml.unknown_token_id", ~0ull));
    special_.pad = to_id(f.get_u64("tokenizer.ggml.padding_token_id", ~0ull));
}

void Tokenizer::Merges_Add(int a, int b, int rank, int result) {
    merges_.push_back({a, b, rank, result});
    uint64_t k = pair_key(a, b);
    auto it = pair_rank_.find(k);
    if (it == pair_rank_.end() || rank < it->second) {
        pair_rank_[k] = rank;
        if (result >= 0) pair_result_[k] = result;
    }
}

void Tokenizer::add_token(const std::string& piece, int id) {
    if (id < 0) id = static_cast<int>(id_to_token_.size());
    if (static_cast<size_t>(id) >= id_to_token_.size()) {
        id_to_token_.resize(id + 1);
        is_special_.resize(id + 1, 0);
    }
    id_to_token_[id] = piece;
    token_to_id_[piece] = id;
    symbol_to_id_[piece] = id;
}

void Tokenizer::add_merge(const std::string& a, const std::string& b, int rank) {
    auto ia = symbol_to_id_.find(a), ib = symbol_to_id_.find(b);
    if (ia == symbol_to_id_.end() || ib == symbol_to_id_.end()) return;
    auto iab = symbol_to_id_.find(a + b);
    Merges_Add(ia->second, ib->second, rank, iab == symbol_to_id_.end() ? -1 : iab->second);
}

int Tokenizer::token_id(const std::string& piece) const {
    auto it = token_to_id_.find(piece);
    return it == token_to_id_.end() ? -1 : it->second;
}

std::string Tokenizer::byte_decode(const std::string& piece) const {
    std::string out;
    out.reserve(piece.size());
    for (uint32_t cp : utf8_codepoints(piece)) {
        auto it = uni_to_byte_.find(cp);
        if (it != uni_to_byte_.end()) out.push_back(static_cast<char>(it->second));
        else append_utf8(out, cp);
    }
    return out;
}

std::string Tokenizer::byte_encode(const std::string& raw) const {
    const int32_t* bt = byte_to_cp_table();
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) append_utf8(out, static_cast<uint32_t>(bt[c]));
    return out;
}

std::string Tokenizer::decode_one(int id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
    if (is_special_[id]) return id_to_token_[id];
    return byte_decode(id_to_token_[id]);
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += decode_one(id);
    return out;
}

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    // Приближение регэкспа предтокенизации Qwen/GPT-4:
    //  (?i:'s|'t|'re|'ve|'m|'ll|'d)
    //  |[^\r\n\p{L}\p{N}]?\p{L}+
    //  |\p{N}
    //  | ?[^\s\p{L}\p{N}]+[\r\n]*
    //  |\s*[\r\n]+
    //  |\s+(?!\S)
    //  |\s+
    std::vector<std::string> pieces;
    const auto cps = utf8_codepoints(text);
    std::vector<size_t> offs(cps.size() + 1);
    {
        size_t p = 0;
        for (size_t i = 0; i < cps.size(); ++i) {
            offs[i] = p;
            uint8_t c = static_cast<uint8_t>(text[p]);
            size_t len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
            p = std::min(text.size(), p + len);
        }
        offs[cps.size()] = text.size();
    }
    auto emit = [&](size_t a, size_t b) {
        if (b > a) pieces.emplace_back(text.substr(offs[a], offs[b] - offs[a]));
    };
    auto is_punct = [](uint32_t c) { return !is_space_cp(c) && !is_letter_cp(c) && !is_digit_cp(c); };

    auto try_contraction = [&](size_t pos) -> size_t {
        const size_t nn = cps.size();
        if (pre_ != "llama4" || pos >= nn || cps[pos] != '\'' || pos + 1 >= nn) return pos;
        auto lower = [](uint32_t x) { return (x >= 'A' && x <= 'Z') ? x + 32 : x; };
        uint32_t c1 = lower(cps[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return pos + 2;
        if (pos + 2 < nn) {
            uint32_t c2 = lower(cps[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return pos + 3;
        }
        return pos;
    };
    size_t i = 0, n = cps.size();
    while (i < n) {
        uint32_t c = cps[i];
        // 1) контракции
        if (pre_ != "llama4" && c == '\'' && i + 1 < n) {
            auto lower = [](uint32_t x) { return (x >= 'A' && x <= 'Z') ? x + 32 : x; };
            uint32_t c1 = lower(cps[i + 1]);
            size_t k = 1;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') k = 2;
            else if (i + 2 < n) {
                uint32_t c2 = lower(cps[i + 2]);
                if ((c1 == 'r' && (c2 == 'e')) || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) k = 3;
            }
            if (k > 1) { emit(i, i + k); i += k; continue; }
        }
        // 2) [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_letter_cp(c)) {
            size_t j = i + 1;
            while (j < n && is_letter_cp(cps[j])) ++j;
            j = try_contraction(j);
            emit(i, j);
            i = j;
            continue;
        }
        if (i + 1 < n && !is_newline_cp(c) && !is_letter_cp(c) && !is_digit_cp(c) && is_letter_cp(cps[i + 1])) {
            size_t j = i + 2;
            while (j < n && is_letter_cp(cps[j])) ++j;
            j = try_contraction(j);
            emit(i, j);
            i = j;
            continue;
        }
        // 3) \p{N} (Qwen/GPT-4) или \p{N}{1,3} (llama4)
        if (is_digit_cp(c)) {
            size_t j = i + 1;
            if (pre_ == "llama4") {
                while (j < n && j - i < 3 && is_digit_cp(cps[j])) ++j;
            }
            emit(i, j);
            i = j;
            continue;
        }
        // 4) ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        if (is_punct(c) || (c == ' ' && i + 1 < n && is_punct(cps[i + 1]))) {
            size_t j = i;
            if (cps[j] == ' ') ++j;
            while (j < n && is_punct(cps[j])) ++j;
            while (j < n && is_newline_cp(cps[j])) ++j;
            emit(i, j);
            i = j;
            continue;
        }
        // 5) \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_space_cp(c)) {
            size_t j = i;
            while (j < n && is_space_cp(cps[j])) ++j;   // весь пробельный прогон [i, j)
            // \s*[\r\n]+: если в прогоне есть перевод строки, матч заканчивается на ПОСЛЕДНЕМ переводе строки
            // (жадный \s* откатывается до позиции, где [\r\n]+ ещё может сматчить хвост из переводов строк).
            size_t last_nl = n;  // позиция последнего перевода строки в прогоне
            for (size_t k = j; k > i; --k)
                if (is_newline_cp(cps[k - 1])) { last_nl = k - 1; break; }
            if (last_nl != n) {
                // [\r\n]+ жадно съест все подряд идущие переводы строк начиная с last_nl (они уже в конце прогона
                // либо за ними пробелы, которые \s* уже не может взять после backtrack).
                size_t end = last_nl + 1;
                while (end < j && is_newline_cp(cps[end])) ++end;
                emit(i, end);
                i = end;
                continue;
            }
            // Нет переводов строк: \s+(?!\S) — жадный \s+, но после него не должно быть не-пробела.
            // Если прогон до конца строки — берём весь; иначе откатываемся на 1 символ (если L >= 2).
            size_t end;
            if (j == n) {
                end = j;                                  // конец текста: (?!\S) выполняется
            } else if (j - i == 1) {
                end = j;                                  // одиночный пробел перед не-пробелом: \s+(?!\S) не может, срабатывает \s+
            } else {
                end = j - 1;                              // оставляем 1 пробел следующей ветке (" return", " …")
            }
            emit(i, end);
            i = end;
            continue;
        }
        // 6) прочее (символ не подошёл ни под одну ветвь — берём одиночный)
        emit(i, i + 1);
        i += 1;
    }
    (void)in_byte_span;
    return pieces;
}

std::vector<int> Tokenizer::bpe_piece(const std::string& piece) const {
    std::vector<int> syms;
    for (uint32_t cp : utf8_codepoints(piece)) {
        // ищем символ в словаре: сначала как готовый токен (обычно один byte-level символ),
        // иначе — как сырой utf-8.
        std::string u;
        append_utf8(u, cp);
        auto it = symbol_to_id_.find(u);
        if (it == symbol_to_id_.end()) {
            auto it2 = token_to_id_.find(u);
            if (it2 != token_to_id_.end()) syms.push_back(it2->second);
            else { syms.clear(); break; }
        } else {
            syms.push_back(it->second);
        }
    }
    if (syms.empty()) return {};

    while (syms.size() > 1) {
        int best_rank = INT32_MAX, best_pos = -1, best_res = -1;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            uint64_t k = pair_key(syms[i], syms[i + 1]);
            auto ir = pair_rank_.find(k);
            if (ir == pair_rank_.end()) continue;
            if (ir->second < best_rank) {
                best_rank = ir->second;
                best_pos = static_cast<int>(i);
                auto ires = pair_result_.find(k);
                best_res = ires == pair_result_.end() ? -1 : ires->second;
            }
        }
        if (best_pos < 0) break;
        if (best_res < 0) break;  // результата пары нет в словаре — дальше нечего мержить
        syms[best_pos] = best_res;
        syms.erase(syms.begin() + best_pos + 1);
    }
    return syms;
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> out;
    if (text.empty()) return out;
    // Быстрый путь для byte-level BPE словаря: если в словаре есть все 256 байтовых символов.
    for (const std::string& piece : pretokenize(text)) {
        std::string mapped = byte_encode(piece);
        // Если для куска есть целый токен — берём его (частый случай для слов из словаря).
        auto full = token_to_id_.find(mapped);
        if (full != token_to_id_.end()) { out.push_back(full->second); continue; }
        auto ids = bpe_piece(mapped);
        if (ids.empty()) continue;
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

std::vector<int> Tokenizer::encode_special(const std::string& text) const {
    std::vector<int> out;
    if (text.empty()) return out;
    std::string seg;
    auto flush = [&]() {
        if (seg.empty()) return;
        auto ids = encode(seg);
        out.insert(out.end(), ids.begin(), ids.end());
        seg.clear();
    };
    size_t i = 0, n = text.size();
    while (i < n) {
        if (text[i] == '<' && i + 2 < n && text[i + 1] == '|') {
            size_t close = text.find("|>", i + 2);
            if (close != std::string::npos) {
                std::string cand = text.substr(i, close + 2 - i);
                auto it = special_map_.find(cand);
                if (it != special_map_.end()) {
                    flush();
                    out.push_back(it->second);
                    i = close + 2;
                    continue;
                }
            }
        }
        seg.push_back(text[i]);
        ++i;
    }
    flush();
    return out;
}

}  // namespace zeus
