// ZeusLLM — минимальный интерпретатор Jinja2-подмножества для chat_template (GGUF).
#include "zeus/jinja.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace zeus {
namespace {

struct Val;
struct Expr;
struct Node;
struct MacroData;

using VList = std::vector<Val>;
using VDict = std::vector<std::pair<std::string, Val>>;
using Block = std::vector<std::shared_ptr<Node>>;

struct Val {
    enum K { UNDEF, NONE, BOOL, INT, DOUBLE, STR, LIST, DICT, NS, MACRO, BUILTIN, METHOD };
    K k = UNDEF;
    bool b = false;
    long long i = 0;
    double d = 0.0;
    std::string s;  // STR value / METHOD name
    std::shared_ptr<VList> list;
    std::shared_ptr<VDict> dict;
    std::shared_ptr<MacroData> macro;
    std::function<Val(const std::vector<Val>&, const VDict&)> builtin;
    std::shared_ptr<Val> self;
};

struct MacroData {
    std::string name;
    std::vector<std::string> params;
    std::vector<std::shared_ptr<Expr>> defaults;
    std::shared_ptr<Block> body;
};

struct Expr {
    enum Kind {
        LIT, VAR, ATTR, INDEX, SLICE, CALL, FILTER, TEST, UNARY, BINARY, TERNARY, LIST, DICT
    } k = LIT;
    Val lit;
    std::string name;  // VAR / ATTR / FILTER / TEST / UNARY op / BINARY op
    std::shared_ptr<Expr> a, b, c;
    std::vector<std::shared_ptr<Expr>> args;
    std::vector<std::pair<std::string, std::shared_ptr<Expr>>> kwargs;
    std::vector<std::pair<std::shared_ptr<Expr>, std::shared_ptr<Expr>>> items;
    bool neg = false;
};

struct Node {
    enum Kind { TEXT, OUT, IF, FOR, SET, MACRO } k = TEXT;
    std::string text;
    std::string name;
    std::string attr;
    std::vector<std::string> path;  // SET: var[.attr...]
    std::shared_ptr<Expr> e;
    Block body, else_body;
    std::vector<std::pair<std::shared_ptr<Expr>, Block>> branches;
    bool has_else = false;
    std::vector<std::string> vars;
    std::vector<std::shared_ptr<Expr>> defaults;
};

std::string trim_copy(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}
bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool is_id_start(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
bool is_id_char(char c) { return is_id_start(c) || (c >= '0' && c <= '9'); }

// ---------- Внутреннее значение из JinjaInput ----------
Val from_input(const JinjaInput& in) {
    Val v;
    switch (in.kind) {
        case JinjaInput::NONE: v.k = Val::NONE; break;
        case JinjaInput::BOOL: v.k = Val::BOOL; v.b = in.b; break;
        case JinjaInput::INT: v.k = Val::INT; v.i = in.i; break;
        case JinjaInput::FLOAT: v.k = Val::DOUBLE; v.d = in.d; break;
        case JinjaInput::STR: v.k = Val::STR; v.s = in.s; break;
        case JinjaInput::LIST:
            v.k = Val::LIST; v.list = std::make_shared<VList>();
            for (const auto& x : in.list) v.list->push_back(from_input(x));
            break;
        case JinjaInput::DICT:
            v.k = Val::DICT; v.dict = std::make_shared<VDict>();
            for (const auto& kv : in.dict) v.dict->emplace_back(kv.first, from_input(kv.second));
            break;
    }
    return v;
}
Val v_none() { Val v; v.k = Val::NONE; return v; }
Val v_bool(bool b) { Val v; v.k = Val::BOOL; v.b = b; return v; }
Val v_int(long long i) { Val v; v.k = Val::INT; v.i = i; return v; }
Val v_double(double d) { Val v; v.k = Val::DOUBLE; v.d = d; return v; }
Val v_str(std::string s) { Val v; v.k = Val::STR; v.s = std::move(s); return v; }
Val v_list(VList l = {}) { Val v; v.k = Val::LIST; v.list = std::make_shared<VList>(std::move(l)); return v; }
Val v_dict(VDict d = {}) { Val v; v.k = Val::DICT; v.dict = std::make_shared<VDict>(std::move(d)); return v; }
Val v_ns(VDict d = {}) { Val v; v.k = Val::NS; v.dict = std::make_shared<VDict>(std::move(d)); return v; }

bool is_undef(const Val& v) { return v.k == Val::UNDEF; }
bool truthy(const Val& v) {
    switch (v.k) {
        case Val::UNDEF: case Val::NONE: return false;
        case Val::BOOL: return v.b;
        case Val::INT: return v.i != 0;
        case Val::DOUBLE: return v.d != 0.0;
        case Val::STR: return !v.s.empty();
        case Val::LIST: return v.list && !v.list->empty();
        case Val::DICT: return v.dict && !v.dict->empty();
        default: return true;
    }
}
const char* kind_name(const Val& v) {
    switch (v.k) {
        case Val::UNDEF: return "undefined"; case Val::NONE: return "none";
        case Val::BOOL: return "bool"; case Val::INT: return "int";
        case Val::DOUBLE: return "float"; case Val::STR: return "string";
        case Val::LIST: return "list"; case Val::DICT: return "dict";
        case Val::NS: return "namespace"; case Val::MACRO: return "macro";
        case Val::BUILTIN: return "function"; default: return "method";
    }
}
std::string jinja_str(const Val& v) {
    switch (v.k) {
        case Val::UNDEF: return "";
        case Val::NONE: return "None";
        case Val::BOOL: return v.b ? "True" : "False";
        case Val::INT: return std::to_string(v.i);
        case Val::DOUBLE: { std::ostringstream os; os << v.d; return os.str(); }
        case Val::STR: return v.s;
        case Val::LIST: {
            std::string s = "[";
            if (v.list) for (size_t i = 0; i < v.list->size(); ++i) {
                if (i) s += ", ";
                const Val& x = (*v.list)[i];
                if (x.k == Val::STR) s += "'" + x.s + "'";
                else s += jinja_str(x);
            }
            return s + "]";
        }
        case Val::DICT: {
            std::string s = "{";
            if (v.dict) for (size_t i = 0; i < v.dict->size(); ++i) {
                if (i) s += ", ";
                s += "'" + (*v.dict)[i].first + "': ";
                const Val& x = (*v.dict)[i].second;
                if (x.k == Val::STR) s += "'" + x.s + "'";
                else s += jinja_str(x);
            }
            return s + "}";
        }
        default: return "";
    }
}
std::string output_str(const Val& v) { return jinja_str(v); }

// ---------- JSON (jinja tojson) ----------
std::string json_escape_str(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\b': o += "\\b"; break;
            case '\f': o += "\\f"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default: {
                if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof buf, "\\u%04x", c); o += buf; }
                else if (c == '<') o += "\\u003c";
                else if (c == '>') o += "\\u003e";
                else if (c == '&') o += "\\u0026";
                else if (c == '\'') o += "\\u0027";
                else if (c >= 0x80) {
                    // UTF-8 -> \uXXXX (ensure_ascii)
                    uint32_t cp = 0; int extra = 0;
                    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
                    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
                    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; extra = 3; }
                    // NB: итерация по байтам; для многобайтных нужно читать продолжения — обработаем в отдельной функции
                    char buf[16];
                    std::snprintf(buf, sizeof buf, "\\u%04x", cp);
                    o += buf;
                    (void)extra;
                } else o.push_back(static_cast<char>(c));
            }
        }
    }
    o += "\"";
    return o;
}
std::string json_escape_utf8(const std::string& s) {
    std::string o = "\"";
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"': o += "\\\""; break;
                case '\\': o += "\\\\"; break;
                case '\b': o += "\\b"; break;
                case '\f': o += "\\f"; break;
                case '\n': o += "\\n"; break;
                case '\r': o += "\\r"; break;
                case '\t': o += "\\t"; break;
                case '<': o += "\\u003c"; break;
                case '>': o += "\\u003e"; break;
                case '&': o += "\\u0026"; break;
                case '\'': o += "\\u0027"; break;
                default:
                    if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                    else o.push_back(static_cast<char>(c));
            }
            ++i;
            continue;
        }
        uint32_t cp = 0; int len = 1;
        if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        for (int j = 1; j < len && i + j < n; ++j) cp = (cp << 6) | (static_cast<unsigned char>(s[i + j]) & 0x3F);
        i += len;
        char b[16];
        if (cp <= 0xFFFF) { std::snprintf(b, sizeof b, "\\u%04x", cp); o += b; }
        else {
            cp -= 0x10000;
            std::snprintf(b, sizeof b, "\\u%04x\\u%04x", 0xD800 + (cp >> 10), 0xDC00 + (cp & 0x3FF));
            o += b;
        }
    }
    o += "\"";
    return o;
}
std::string to_json(const Val& v) {
    switch (v.k) {
        case Val::UNDEF: case Val::NONE: return "null";
        case Val::BOOL: return v.b ? "true" : "false";
        case Val::INT: return std::to_string(v.i);
        case Val::DOUBLE: {
            if (std::isfinite(v.d)) { std::ostringstream os; os << v.d; return os.str(); }
            return "null";
        }
        case Val::STR: return json_escape_utf8(v.s);
        case Val::LIST: {
            std::string s = "[";
            if (v.list) for (size_t i = 0; i < v.list->size(); ++i) {
                if (i) s += ", ";
                s += to_json((*v.list)[i]);
            }
            return s + "]";
        }
        case Val::DICT: case Val::NS: {
            VDict sorted;
            if (v.dict) sorted = *v.dict;
            std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            std::string s = "{";
            bool first = true;
            // дедупликация ключей (последний выигрывает)
            VDict uniq;
            for (const auto& kv : sorted) {
                if (!uniq.empty() && uniq.back().first == kv.first) uniq.back().second = kv.second;
                else uniq.push_back(kv);
            }
            for (const auto& kv : uniq) {
                if (!first) s += ", ";
                first = false;
                s += json_escape_utf8(kv.first) + ": " + to_json(kv.second);
            }
            return s + "}";
        }
        default: return "null";
    }
}

// ---------- Лексер выражений ----------
struct Tok {
    enum T { END, ID, INT, FLOAT, STR, OP } t = END;
    std::string s;
    long long i = 0;
    double d = 0.0;
};

std::vector<Tok> lex_expr(const std::string& src) {
    std::vector<Tok> out;
    size_t i = 0, n = src.size();
    while (i < n) {
        char c = src[i];
        if (is_ws(c)) { ++i; continue; }
        if (is_id_start(c)) {
            size_t j = i + 1;
            while (j < n && is_id_char(src[j])) ++j;
            Tok t; t.t = Tok::ID; t.s = src.substr(i, j - i);
            out.push_back(t); i = j; continue;
        }
        if (c >= '0' && c <= '9') {
            size_t j = i;
            bool flt = false;
            while (j < n && src[j] >= '0' && src[j] <= '9') ++j;
            if (j < n && src[j] == '.' && j + 1 < n && src[j + 1] >= '0' && src[j + 1] <= '9') {
                flt = true; ++j;
                while (j < n && src[j] >= '0' && src[j] <= '9') ++j;
            }
            Tok t;
            if (flt) { t.t = Tok::FLOAT; t.d = std::strtod(src.substr(i, j - i).c_str(), nullptr); }
            else { t.t = Tok::INT; t.i = std::strtoll(src.substr(i, j - i).c_str(), nullptr, 10); }
            out.push_back(t); i = j; continue;
        }
        if (c == '\'' || c == '"') {
            char q = c; ++i;
            std::string v;
            while (i < n && src[i] != q) {
                char ch = src[i++];
                if (ch == '\\' && i < n) {
                    char e = src[i++];
                    switch (e) {
                        case 'n': v.push_back('\n'); break;
                        case 'r': v.push_back('\r'); break;
                        case 't': v.push_back('\t'); break;
                        case '\\': v.push_back('\\'); break;
                        case '\'': v.push_back('\''); break;
                        case '"': v.push_back('"'); break;
                        case 'b': v.push_back('\b'); break;
                        case 'f': v.push_back('\f'); break;
                        default: v.push_back(e); break;
                    }
                } else v.push_back(ch);
            }
            if (i < n) ++i;
            Tok t; t.t = Tok::STR; t.s = std::move(v);
            out.push_back(t); continue;
        }
        // операторы
        auto two = [&](const char* op) { return i + 1 < n && src[i] == op[0] && src[i + 1] == op[1]; };
        if (two("==") || two("!=") || two("<=") || two(">=") || two("//") || two("**")) {
            Tok t; t.t = Tok::OP; t.s = src.substr(i, 2); out.push_back(t); i += 2; continue;
        }
        Tok t; t.t = Tok::OP; t.s = std::string(1, c);
        out.push_back(t); ++i;
    }
    Tok e; e.t = Tok::END;
    out.push_back(e);
    return out;
}

// ---------- Парсер выражений ----------
struct ExprParser {
    std::vector<Tok> toks;
    size_t pos = 0;
    explicit ExprParser(const std::string& src) : toks(lex_expr(src)) {}
    const Tok& peek(size_t o = 0) const { return toks[std::min(pos + o, toks.size() - 1)]; }
    Tok next() { return toks[pos++]; }
    bool is_op(const char* s) const { return peek().t == Tok::OP && peek().s == s; }
    bool is_id(const char* s) const { return peek().t == Tok::ID && peek().s == s; }
    void expect_op(const char* s) {
        if (!is_op(s)) throw std::runtime_error(std::string("jinja: expected '") + s + "' near '" + peek().s + "'");
        ++pos;
    }
    void expect_id(const char* s) {
        if (!is_id(s)) throw std::runtime_error(std::string("jinja: expected '") + s + "' near '" + peek().s + "'");
        ++pos;
    }
    std::shared_ptr<Expr> parse() {
        auto e = parse_ternary();
        if (peek().t != Tok::END) throw std::runtime_error("jinja: trailing tokens near '" + peek().s + "'");
        return e;
    }
    std::shared_ptr<Expr> mk(Expr::Kind k) { auto e = std::make_shared<Expr>(); e->k = k; return e; }
    std::shared_ptr<Expr> parse_ternary() {
        auto e = parse_or();
        if (is_id("if")) {
            next();
            auto cond = parse_or();
            expect_id("else");
            auto el = parse_ternary();
            auto t = mk(Expr::TERNARY); t->a = e; t->b = cond; t->c = el;
            return t;
        }
        return e;
    }
    std::shared_ptr<Expr> parse_or() {
        auto e = parse_and();
        while (is_id("or")) { next(); auto r = parse_and(); auto n = mk(Expr::BINARY); n->name = "or"; n->a = e; n->b = r; e = n; }
        return e;
    }
    std::shared_ptr<Expr> parse_and() {
        auto e = parse_not();
        while (is_id("and")) { next(); auto r = parse_not(); auto n = mk(Expr::BINARY); n->name = "and"; n->a = e; n->b = r; e = n; }
        return e;
    }
    std::shared_ptr<Expr> parse_not() {
        if (is_id("not")) { next(); auto a = parse_not(); auto n = mk(Expr::UNARY); n->name = "not"; n->a = a; return n; }
        return parse_compare();
    }
    bool starts_primary() const {
        const Tok& t = peek();
        if (t.t == Tok::ID) {
            return !(t.s == "and" || t.s == "or" || t.s == "not" && false || t.s == "else" || t.s == "elif" ||
                     t.s == "if" || t.s == "in" || t.s == "is");
        }
        if (t.t == Tok::INT || t.t == Tok::FLOAT || t.t == Tok::STR) return true;
        if (t.t == Tok::OP && (t.s == "(" || t.s == "[" || t.s == "{" || t.s == "-" || t.s == "+")) return true;
        return false;
    }
    std::shared_ptr<Expr> parse_compare() {
        auto e = parse_add();
        for (;;) {
            if (peek().t == Tok::OP && (peek().s == "==" || peek().s == "!=" || peek().s == "<" || peek().s == "<=" ||
                                        peek().s == ">" || peek().s == ">=")) {
                std::string op = next().s;
                auto r = parse_add();
                auto n = mk(Expr::BINARY); n->name = op; n->a = e; n->b = r; e = n;
                continue;
            }
            if (is_id("in")) {
                next(); auto r = parse_add();
                auto n = mk(Expr::BINARY); n->name = "in"; n->a = e; n->b = r; e = n; continue;
            }
            if (is_id("not") && peek(1).t == Tok::ID && peek(1).s == "in") {
                next(); next(); auto r = parse_add();
                auto n = mk(Expr::BINARY); n->name = "not in"; n->a = e; n->b = r; e = n; continue;
            }
            if (is_id("is")) {
                next();
                bool neg = false;
                if (is_id("not")) { neg = true; next(); }
                if (peek().t != Tok::ID) throw std::runtime_error("jinja: expected test name");
                std::string tname = next().s;
                auto n = mk(Expr::TEST); n->a = e; n->name = tname; n->neg = neg;
                if (is_op("(")) {
                    ++pos;
                    parse_call_args(n->args, n->kwargs);
                } else if (starts_primary()) {
                    // тест с аргументом без скобок (is sameas false)
                    n->args.push_back(parse_add());
                }
                e = n; continue;
            }
            break;
        }
        return e;
    }
    std::shared_ptr<Expr> parse_add() {
        auto e = parse_mul();
        while (peek().t == Tok::OP && (peek().s == "+" || peek().s == "-" || peek().s == "~")) {
            std::string op = next().s;
            auto r = parse_mul();
            auto n = mk(Expr::BINARY); n->name = op; n->a = e; n->b = r; e = n;
        }
        return e;
    }
    std::shared_ptr<Expr> parse_mul() {
        auto e = parse_unary();
        while (peek().t == Tok::OP && (peek().s == "*" || peek().s == "/" || peek().s == "//" || peek().s == "%")) {
            std::string op = next().s;
            auto r = parse_unary();
            auto n = mk(Expr::BINARY); n->name = op; n->a = e; n->b = r; e = n;
        }
        return e;
    }
    std::shared_ptr<Expr> parse_unary() {
        if (peek().t == Tok::OP && (peek().s == "-" || peek().s == "+")) {
            std::string op = next().s;
            auto a = parse_unary();
            auto n = mk(Expr::UNARY); n->name = op; n->a = a; return n;
        }
        return parse_postfix();
    }
    void parse_call_args(std::vector<std::shared_ptr<Expr>>& args,
                         std::vector<std::pair<std::string, std::shared_ptr<Expr>>>& kwargs) {
        if (is_op(")")) { ++pos; return; }
        for (;;) {
            if (peek().t == Tok::ID && peek(1).t == Tok::OP && peek(1).s == "=") {
                std::string key = next().s; next();  // =
                kwargs.emplace_back(key, parse_ternary());
            } else {
                args.push_back(parse_ternary());
            }
            if (is_op(",")) { ++pos; if (is_op(")")) { ++pos; return; } continue; }
            expect_op(")");
            return;
        }
    }
    std::shared_ptr<Expr> parse_postfix() {
        auto e = parse_primary();
        for (;;) {
            if (is_op(".")) {
                next();
                if (peek().t != Tok::ID) throw std::runtime_error("jinja: expected attr name");
                std::string attr = next().s;
                auto n = mk(Expr::ATTR); n->a = e; n->name = attr; e = n; continue;
            }
            if (is_op("[")) {
                next();
                auto n = mk(Expr::INDEX);
                if (is_op(":")) {
                    n->k = Expr::SLICE; n->a = e;
                    next();
                    if (!is_op("]")) n->c = parse_ternary();
                    expect_op("]");
                    e = n; continue;
                }
                auto idx = parse_ternary();
                if (is_op(":")) {
                    next();
                    auto s = mk(Expr::SLICE); s->a = e; s->b = idx;
                    if (!is_op("]")) s->c = parse_ternary();
                    expect_op("]");
                    e = s; continue;
                }
                expect_op("]");
                n->a = e; n->b = idx; e = n; continue;
            }
            if (is_op("(")) {
                next();
                auto n = mk(Expr::CALL); n->a = e;
                parse_call_args(n->args, n->kwargs);
                e = n; continue;
            }
            if (is_op("|")) {
                next();
                if (peek().t != Tok::ID) throw std::runtime_error("jinja: expected filter name");
                auto n = mk(Expr::FILTER); n->a = e; n->name = next().s;
                if (is_op("(")) { next(); parse_call_args(n->args, n->kwargs); }
                e = n; continue;
            }
            break;
        }
        return e;
    }
    std::shared_ptr<Expr> parse_primary() {
        const Tok& t = peek();
        if (t.t == Tok::STR) { ++pos; auto n = mk(Expr::LIT); n->lit = v_str(t.s); return n; }
        if (t.t == Tok::INT) { ++pos; auto n = mk(Expr::LIT); n->lit = v_int(t.i); return n; }
        if (t.t == Tok::FLOAT) { ++pos; auto n = mk(Expr::LIT); n->lit = v_double(t.d); return n; }
        if (t.t == Tok::ID) {
            ++pos;
            if (t.s == "true" || t.s == "True") { auto n = mk(Expr::LIT); n->lit = v_bool(true); return n; }
            if (t.s == "false" || t.s == "False") { auto n = mk(Expr::LIT); n->lit = v_bool(false); return n; }
            if (t.s == "none" || t.s == "None") { auto n = mk(Expr::LIT); n->lit = v_none(); return n; }
            auto n = mk(Expr::VAR); n->name = t.s; return n;
        }
        if (is_op("(")) {
            ++pos;
            auto e = parse_ternary();
            expect_op(")");
            return e;
        }
        if (is_op("[")) {
            ++pos;
            auto n = mk(Expr::LIST);
            if (is_op("]")) { ++pos; return n; }
            for (;;) {
                n->args.push_back(parse_ternary());
                if (is_op(",")) { ++pos; if (is_op("]")) { ++pos; return n; } continue; }
                expect_op("]");
                return n;
            }
        }
        if (is_op("{")) {
            ++pos;
            auto n = mk(Expr::DICT);
            if (is_op("}")) { ++pos; return n; }
            for (;;) {
                auto key = parse_ternary();
                expect_op(":");
                auto val = parse_ternary();
                n->items.emplace_back(key, val);
                if (is_op(",")) { ++pos; if (is_op("}")) { ++pos; return n; } continue; }
                expect_op("}");
                return n;
            }
        }
        throw std::runtime_error("jinja: unexpected token '" + t.s + "'");
    }
};

// ---------- Интерпретатор ----------
struct Interp {
    std::vector<VDict> scopes;
    std::string err;

    Interp() { scopes.emplace_back(); }
    VDict& base_scope() { return scopes.front(); }

    void set_var(const std::string& name, Val v) {
        VDict& sc = scopes.back();
        for (auto& kv : sc) if (kv.first == name) { kv.second = std::move(v); return; }
        sc.emplace_back(name, std::move(v));
    }
    Val* lookup(const std::string& name) {
        for (int i = static_cast<int>(scopes.size()) - 1; i >= 0; --i)
            for (auto& kv : scopes[i]) if (kv.first == name) return &kv.second;
        return nullptr;
    }
    Val resolve(const std::string& name) {
        if (Val* v = lookup(name)) return *v;
        Val u; return u;
    }

    // Глобальные встроенные функции
    void init_globals() {
        Val ns;
        ns.k = Val::BUILTIN;
        ns.builtin = [](const std::vector<Val>& args, const VDict& kwargs) {
            (void)args;
            Val v; v.k = Val::NS; v.dict = std::make_shared<VDict>();
            for (const auto& kv : kwargs) v.dict->emplace_back(kv.first, kv.second);
            return v;
        };
        set_var("namespace", ns);
        Val raise;
        raise.k = Val::BUILTIN;
        raise.builtin = [](const std::vector<Val>& args, const VDict& kwargs) -> Val {
            (void)kwargs;
            throw std::runtime_error(args.empty() ? "jinja: raise_exception" : jinja_str(args[0]));
        };
        set_var("raise_exception", raise);
    }

    static Val* dict_find(const Val& v, const std::string& key) {
        if (!v.dict) return nullptr;
        for (auto& kv : *v.dict) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    Val getattr_val(const Val& basev, const std::string& name) {
        if (basev.k == Val::UNDEF || basev.k == Val::NONE) return Val{};
        if (basev.k == Val::DICT || basev.k == Val::NS) {
            if (Val* f = dict_find(basev, name)) return *f;
            // методы
            if (name == "get" || name == "items" || name == "keys" || name == "values" || name == "copy") {
                Val m; m.k = Val::METHOD; m.s = name; m.self = std::make_shared<Val>(basev);
                return m;
            }
            return Val{};
        }
        if (basev.k == Val::STR || basev.k == Val::LIST) {
            if (name == "replace" || name == "split" || name == "strip" || name == "lower" || name == "upper" ||
                name == "startswith" || name == "endswith" || name == "strip" || name == "format" ||
                name == "strftime" || name == "rstrip" || name == "lstrip" || name == "join" || name == "count") {
                Val m; m.k = Val::METHOD; m.s = name; m.self = std::make_shared<Val>(basev);
                return m;
            }
            return Val{};
        }
        return Val{};
    }
    Val call_val(const Val& fn, std::vector<Val>& args, VDict& kwargs) {
        if (fn.k == Val::BUILTIN) {
            try { return fn.builtin(args, kwargs); }
            catch (const std::exception& e) { throw std::runtime_error(e.what()); }
        }
        if (fn.k == Val::MACRO) {
            auto md = fn.macro;
            VDict loc;
            // значения по умолчанию
            for (size_t pi = 0; pi < md->params.size(); ++pi) {
                Val pv;
                if (pi < args.size()) pv = args[pi];
                else {
                    // именованный аргумент?
                    bool got = false;
                    for (const auto& kv : kwargs) if (kv.first == md->params[pi]) { pv = kv.second; got = true; break; }
                    if (!got && pi < md->defaults.size() && md->defaults[pi]) pv = eval(md->defaults[pi]);
                    else if (!got) pv = Val{};
                }
                loc.emplace_back(md->params[pi], pv);
            }
            scopes.push_back(std::move(loc));
            std::string out;
            try {
                out = render_block(*md->body);
            } catch (...) { scopes.pop_back(); throw; }
            scopes.pop_back();
            return v_str(out);
        }
        if (fn.k == Val::METHOD) {
            const Val& self = *fn.self;
            const std::string& m = fn.s;
            auto arg = [&](size_t idx, Val def = Val{}) { return idx < args.size() ? args[idx] : def; };
            if (self.k == Val::DICT || self.k == Val::NS) {
                if (m == "get") {
                    std::string key = jinja_str(arg(0, v_str("")));
                    if (Val* f = dict_find(self, key)) return *f;
                    return arg(1, v_none());
                }
                if (m == "items") {
                    VList l;
                    if (self.dict) for (const auto& kv : *self.dict) {
                        VList pair{v_str(kv.first), kv.second};
                        l.push_back(v_list(std::move(pair)));
                    }
                    return v_list(std::move(l));
                }
                if (m == "keys") {
                    VList l;
                    if (self.dict) for (const auto& kv : *self.dict) l.push_back(v_str(kv.first));
                    return v_list(std::move(l));
                }
                if (m == "values") {
                    VList l;
                    if (self.dict) for (const auto& kv : *self.dict) l.push_back(kv.second);
                    return v_list(std::move(l));
                }
                if (m == "copy") return self;
            }
            if (self.k == Val::STR) {
                if (m == "replace") {
                    std::string s = self.s, old = jinja_str(arg(0, v_str(""))), nw = jinja_str(arg(1, v_str("")));
                    if (old.empty()) return v_str(s);
                    size_t pos = 0;
                    while ((pos = s.find(old, pos)) != std::string::npos) {
                        s.replace(pos, old.size(), nw);
                        pos += nw.size();
                    }
                    return v_str(s);
                }
                if (m == "split") {
                    std::string sep = args.empty() ? "" : jinja_str(args[0]);
                    VList l;
                    if (sep.empty()) {
                        // split по whitespace
                        std::istringstream is(self.s); std::string w;
                        while (is >> w) l.push_back(v_str(w));
                    } else {
                        size_t pos = 0;
                        while (true) {
                            size_t q = self.s.find(sep, pos);
                            if (q == std::string::npos) { l.push_back(v_str(self.s.substr(pos))); break; }
                            l.push_back(v_str(self.s.substr(pos, q - pos)));
                            pos = q + sep.size();
                        }
                    }
                    return v_list(std::move(l));
                }
                if (m == "strip") return v_str(trim_copy(self.s));
                if (m == "rstrip" || m == "lstrip") {
                    std::string s = self.s;
                    if (m == "rstrip") { while (!s.empty() && is_ws(s.back())) s.pop_back(); }
                    else { size_t i = 0; while (i < s.size() && is_ws(s[i])) ++i; s = s.substr(i); }
                    return v_str(s);
                }
                if (m == "lower") { std::string s = self.s; for (char& c : s) c = std::tolower((unsigned char)c); return v_str(s); }
                if (m == "upper") { std::string s = self.s; for (char& c : s) c = std::toupper((unsigned char)c); return v_str(s); }
                if (m == "startswith") { std::string p = jinja_str(arg(0)); return v_bool(self.s.rfind(p, 0) == 0); }
                if (m == "endswith") { std::string p = jinja_str(arg(0)); return v_bool(self.s.size() >= p.size() && self.s.compare(self.s.size() - p.size(), p.size(), p) == 0); }
                if (m == "count") {
                    std::string p = jinja_str(arg(0)); size_t c = 0, pos = 0;
                    if (!p.empty()) while ((pos = self.s.find(p, pos)) != std::string::npos) { ++c; pos += p.size(); }
                    return v_int(static_cast<long long>(c));
                }
                return v_str(self.s);
            }
            if (self.k == Val::LIST && m == "count") {
                long long c = 0;
                for (const auto& x : *self.list) {
                    const Val& y = arg(0);
                    if (x.k == y.k && x.k == Val::STR && x.s == y.s) ++c;
                    else if (x.k == y.k && x.k == Val::INT && x.i == y.i) ++c;
                }
                return v_int(c);
            }
        }
        throw std::runtime_error("jinja: value is not callable (" + std::string(kind_name(fn)) + ")");
    }

    Val apply_test(const std::string& name, bool neg, const Val& v, const std::vector<Val>& args) {
        bool r = false;
        if (name == "defined") r = v.k != Val::UNDEF;
        else if (name == "none") r = v.k == Val::NONE;
        else if (name == "string") r = v.k == Val::STR;
        else if (name == "mapping") r = (v.k == Val::DICT || v.k == Val::NS);
        else if (name == "boolean") r = v.k == Val::BOOL;
        else if (name == "number") r = (v.k == Val::INT || v.k == Val::DOUBLE);
        else if (name == "iterable") r = (v.k == Val::LIST || v.k == Val::DICT || v.k == Val::NS || v.k == Val::STR);
        else if (name == "sequence") r = (v.k == Val::LIST || v.k == Val::STR);
        else if (name == "sameas") {
            const Val& o = args.empty() ? Val{} : args[0];
            r = (v.k == o.k) && ((v.k == Val::BOOL && v.b == o.b) || (v.k == Val::NONE) ||
                                 (v.k == Val::INT && v.i == o.i) || (v.k == Val::STR && v.s == o.s));
        } else if (name == "equalto" || name == "eq") {
            r = args.size() && ((v.k == Val::INT && args[0].k == Val::INT && v.i == args[0].i) ||
                                (v.k == Val::STR && args[0].k == Val::STR && v.s == args[0].s) ||
                                (v.k == Val::BOOL && args[0].k == Val::BOOL && v.b == args[0].b));
        } else if (name == "truthy") r = truthy(v);
        else if (name == "falsy") r = !truthy(v);
        else throw std::runtime_error("jinja: unknown test '" + name + "'");
        return v_bool(neg ? !r : r);
    }

    bool val_equal(const Val& a, const Val& b) {
        if (a.k != b.k) {
            if ((a.k == Val::INT || a.k == Val::DOUBLE) && (b.k == Val::INT || b.k == Val::DOUBLE)) {
                double x = a.k == Val::INT ? (double)a.i : a.d;
                double y = b.k == Val::INT ? (double)b.i : b.d;
                return x == y;
            }
            return false;
        }
        switch (a.k) {
            case Val::UNDEF: case Val::NONE: return true;
            case Val::BOOL: return a.b == b.b;
            case Val::INT: return a.i == b.i;
            case Val::DOUBLE: return a.d == b.d;
            case Val::STR: return a.s == b.s;
            default: return a.list == b.list && a.dict == b.dict;
        }
    }
    bool contains(const Val& container, const Val& item) {
        if (container.k == Val::STR) {
            if (item.k != Val::STR) return false;
            return container.s.find(item.s) != std::string::npos;
        }
        if (container.k == Val::LIST || container.k == Val::DICT || container.k == Val::NS) {
            std::string key = (item.k == Val::STR) ? item.s : jinja_str(item);
            if (container.k == Val::LIST) {
                if (item.k != Val::STR) return false;
                if (!container.list) return false;
                for (const auto& x : *container.list) if (x.k == Val::STR && x.s == key) return true;
                return false;
            }
            return dict_find(container, key) != nullptr;
        }
        return false;
    }

    Val eval(const std::shared_ptr<Expr>& e) {
        if (!e) return Val{};
        switch (e->k) {
            case Expr::LIT: return e->lit;
            case Expr::VAR: return resolve(e->name);
            case Expr::ATTR: return getattr_val(eval(e->a), e->name);
            case Expr::INDEX: {
                Val base = eval(e->a);
                Val idx = eval(e->b);
                if (base.k == Val::LIST) {
                    long long i = idx.k == Val::INT ? idx.i : std::strtoll(jinja_str(idx).c_str(), nullptr, 10);
                    if (i < 0) i += static_cast<long long>(base.list->size());
                    if (i < 0 || i >= static_cast<long long>(base.list->size())) return Val{};
                    return (*base.list)[static_cast<size_t>(i)];
                }
                if (base.k == Val::STR) {
                    long long i = idx.k == Val::INT ? idx.i : 0;
                    if (i < 0) i += static_cast<long long>(base.s.size());
                    if (i < 0 || i >= static_cast<long long>(base.s.size())) return Val{};
                    return v_str(std::string(1, base.s[static_cast<size_t>(i)]));
                }
                if (base.k == Val::DICT || base.k == Val::NS) {
                    std::string key = idx.k == Val::STR ? idx.s : jinja_str(idx);
                    if (Val* f = dict_find(base, key)) return *f;
                    return Val{};
                }
                if (base.k == Val::UNDEF) return Val{};
                return Val{};
            }
            case Expr::SLICE: {
                Val base = eval(e->a);
                auto idx_of = [&](const std::shared_ptr<Expr>& x, long long len, long long def) -> long long {
                    if (!x) return def;
                    Val v = eval(x);
                    if (v.k == Val::NONE) return def;
                    long long i = v.k == Val::INT ? v.i : std::strtoll(jinja_str(v).c_str(), nullptr, 10);
                    if (i < 0) i += len;
                    if (i < 0) i = 0;
                    if (i > len) i = len;
                    return i;
                };
                if (base.k == Val::LIST && base.list) {
                    long long len = static_cast<long long>(base.list->size());
                    long long st = idx_of(e->b, len, 0), en = idx_of(e->c, len, len);
                    VList l;
                    for (long long i = st; i < en; ++i) l.push_back((*base.list)[static_cast<size_t>(i)]);
                    return v_list(std::move(l));
                }
                if (base.k == Val::STR) {
                    long long len = static_cast<long long>(base.s.size());
                    long long st = idx_of(e->b, len, 0), en = idx_of(e->c, len, len);
                    if (en < st) en = st;
                    return v_str(base.s.substr(static_cast<size_t>(st), static_cast<size_t>(en - st)));
                }
                return Val{};
            }
            case Expr::CALL: {
                Val fn = eval(e->a);
                std::vector<Val> args;
                args.reserve(e->args.size());
                for (const auto& a : e->args) args.push_back(eval(a));
                VDict kwargs;
                for (const auto& kv : e->kwargs) kwargs.emplace_back(kv.first, eval(kv.second));
                return call_val(fn, args, kwargs);
            }
            case Expr::FILTER: {
                Val v = eval(e->a);
                std::vector<Val> args;
                for (const auto& a : e->args) args.push_back(eval(a));
                VDict kwargs;
                for (const auto& kv : e->kwargs) kwargs.emplace_back(kv.first, eval(kv.second));
                return apply_filter(e->name, v, args, kwargs);
            }
            case Expr::TEST: {
                Val v = eval(e->a);
                std::vector<Val> args;
                for (const auto& a : e->args) args.push_back(eval(a));
                return apply_test(e->name, e->neg, v, args);
            }
            case Expr::UNARY: {
                Val v = eval(e->a);
                if (e->name == "not") return v_bool(!truthy(v));
                if (e->name == "-") {
                    if (v.k == Val::INT) return v_int(-v.i);
                    if (v.k == Val::DOUBLE) return v_double(-v.d);
                }
                if (e->name == "+") return v;
                return Val{};
            }
            case Expr::BINARY: {
                const std::string& op = e->name;
                if (op == "and") { Val a = eval(e->a); if (!truthy(a)) return a; return eval(e->b); }
                if (op == "or") { Val a = eval(e->a); if (truthy(a)) return a; return eval(e->b); }
                Val a = eval(e->a), b = eval(e->b);
                if (op == "~") return v_str(jinja_str(a) + jinja_str(b));
                if (op == "==") return v_bool(val_equal(a, b));
                if (op == "!=") return v_bool(!val_equal(a, b));
                if (op == "<" || op == "<=" || op == ">" || op == ">=") {
                    auto num = [](const Val& x) { return x.k == Val::INT ? (double)x.i : (x.k == Val::DOUBLE ? x.d : 0.0); };
                    if (a.k == Val::STR && b.k == Val::STR) {
                        int c = a.s.compare(b.s);
                        if (op == "<") return v_bool(c < 0);
                        if (op == "<=") return v_bool(c <= 0);
                        if (op == ">") return v_bool(c > 0);
                        return v_bool(c >= 0);
                    }
                    double x = num(a), y = num(b);
                    if (op == "<") return v_bool(x < y);
                    if (op == "<=") return v_bool(x <= y);
                    if (op == ">") return v_bool(x > y);
                    return v_bool(x >= y);
                }
                if (op == "in") return v_bool(contains(b, a));
                if (op == "not in") return v_bool(!contains(b, a));
                if (op == "+") {
                    if (a.k == Val::STR && b.k == Val::STR) return v_str(a.s + b.s);
                    if (a.k == Val::LIST && b.k == Val::LIST) {
                        VList l = *a.list;
                        l.insert(l.end(), b.list->begin(), b.list->end());
                        return v_list(std::move(l));
                    }
                    if (a.k == Val::INT && b.k == Val::INT) return v_int(a.i + b.i);
                    if ((a.k == Val::INT || a.k == Val::DOUBLE) && (b.k == Val::INT || b.k == Val::DOUBLE)) {
                        double x = a.k == Val::INT ? (double)a.i : a.d;
                        double y = b.k == Val::INT ? (double)b.i : b.d;
                        return v_double(x + y);
                    }
                    return Val{};
                }
                if (op == "-" || op == "*" || op == "/" || op == "//" || op == "%") {
                    auto num = [](const Val& x) { return x.k == Val::INT ? (double)x.i : (x.k == Val::DOUBLE ? x.d : 0.0); };
                    if (op == "*" && a.k == Val::STR && b.k == Val::INT) {
                        std::string s;
                        for (long long k = 0; k < b.i; ++k) s += a.s;
                        return v_str(s);
                    }
                    double x = num(a), y = num(b);
                    if (op == "-") return v_double(x - y);
                    if (op == "*") return v_double(x * y);
                    if (op == "/") return v_double(y == 0 ? 0 : x / y);
                    if (op == "//") return v_int(static_cast<long long>(std::floor(y == 0 ? 0 : x / y)));
                    return v_int(static_cast<long long>(std::fmod(x, y == 0 ? 1 : y)));
                }
                return Val{};
            }
            case Expr::TERNARY: {
                Val c = eval(e->b);
                return truthy(c) ? eval(e->a) : eval(e->c);
            }
            case Expr::LIST: {
                VList l;
                for (const auto& x : e->args) l.push_back(eval(x));
                return v_list(std::move(l));
            }
            case Expr::DICT: {
                VDict d;
                for (const auto& kv : e->items) {
                    Val key = eval(kv.first);
                    d.emplace_back(key.k == Val::STR ? key.s : jinja_str(key), eval(kv.second));
                }
                return v_dict(std::move(d));
            }
        }
        return Val{};
    }

    Val apply_filter(const std::string& name, const Val& v, const std::vector<Val>& args, const VDict& kwargs) {
        auto kw = [&](const std::string& k, bool def) -> bool {
            for (const auto& kv : kwargs) if (kv.first == k) return truthy(kv.second);
            return def;
        };
        if (name == "default" || name == "d") {
            bool boolean = false;
            if (args.size() >= 2) boolean = truthy(args[1]);
            for (const auto& kv : kwargs) if (kv.first == "boolean") boolean = truthy(kv.second);
            Val def = args.empty() ? v_str("") : args[0];
            bool use_def = (v.k == Val::UNDEF) || (boolean && !truthy(v));
            return use_def ? def : v;
        }
        if (name == "string") return v_str(jinja_str(v));
        if (name == "replace") {
            std::string old = args.size() > 0 ? jinja_str(args[0]) : "";
            std::string nw = args.size() > 1 ? jinja_str(args[1]) : "";
            long long cnt = args.size() > 2 ? (args[2].k == Val::INT ? args[2].i : -1) : -1;
            std::string s = jinja_str(v);
            if (old.empty()) return v_str(s);
            std::string o; size_t pos = 0; long long done = 0;
            while (true) {
                size_t q = s.find(old, pos);
                if (q == std::string::npos || (cnt >= 0 && done >= cnt)) { o += s.substr(pos); break; }
                o += s.substr(pos, q - pos);
                o += nw;
                pos = q + old.size();
                ++done;
            }
            return v_str(o);
        }
        if (name == "lower") { std::string s = jinja_str(v); for (char& c : s) c = std::tolower((unsigned char)c); return v_str(s); }
        if (name == "upper") { std::string s = jinja_str(v); for (char& c : s) c = std::toupper((unsigned char)c); return v_str(s); }
        if (name == "trim") return v_str(trim_copy(jinja_str(v)));
        if (name == "join") {
            std::string sep = args.empty() ? "" : jinja_str(args[0]);
            std::string out;
            if (v.k == Val::LIST && v.list) {
                for (size_t i = 0; i < v.list->size(); ++i) {
                    if (i) out += sep;
                    out += jinja_str((*v.list)[i]);
                }
            }
            return v_str(out);
        }
        if (name == "length" || name == "count") {
            if (v.k == Val::STR) return v_int(static_cast<long long>(v.s.size()));
            if (v.k == Val::LIST && v.list) return v_int(static_cast<long long>(v.list->size()));
            if ((v.k == Val::DICT || v.k == Val::NS) && v.dict) return v_int(static_cast<long long>(v.dict->size()));
            return v_int(0);
        }
        if (name == "tojson") return v_str(to_json(v));
        if (name == "unique") {
            bool cs = kw("case_sensitive", false);
            std::string keyname = args.empty() ? "" : jinja_str(args[0]);
            (void)keyname;
            VList l; std::unordered_set<std::string> seen;
            if (v.k == Val::LIST && v.list) for (const auto& x : *v.list) {
                std::string s = jinja_str(x);
                if (!cs) for (char& c : s) c = std::tolower((unsigned char)c);
                if (seen.insert(s).second) l.push_back(x);
            }
            return v_list(std::move(l));
        }
        if (name == "sort") {
            bool cs = kw("case_sensitive", false);
            VList l = (v.k == Val::LIST && v.list) ? *v.list : VList{};
            std::sort(l.begin(), l.end(), [&](const Val& a, const Val& b) {
                if (a.k == Val::INT && b.k == Val::INT) return a.i < b.i;
                std::string x = jinja_str(a), y = jinja_str(b);
                if (!cs) for (char& c : x) c = std::tolower((unsigned char)c);
                if (!cs) for (char& c : y) c = std::tolower((unsigned char)c);
                return x < y;
            });
            return v_list(std::move(l));
        }
        if (name == "first") return (v.k == Val::LIST && v.list && !v.list->empty()) ? v.list->front() : Val{};
        if (name == "last") return (v.k == Val::LIST && v.list && !v.list->empty()) ? v.list->back() : Val{};
        if (name == "safe") return v;
        throw std::runtime_error("jinja: unknown filter '" + name + "'");
    }

    // ---------- Рендер AST ----------
    std::string render_block(const Block& b) {
        std::string out;
        for (const auto& n : b) render_node(*n, out);
        return out;
    }
    void render_node(const Node& n, std::string& out) {
        switch (n.k) {
            case Node::TEXT: out += n.text; break;
            case Node::OUT: out += output_str(eval(n.e)); break;
            case Node::IF: {
                bool done = false;
                for (const auto& br : n.branches) {
                    if (truthy(eval(br.first))) { out += render_block(br.second); done = true; break; }
                }
                if (!done && n.has_else) out += render_block(n.else_body);
                break;
            }
            case Node::FOR: {
                Val it = eval(n.e);
                VList items;
                if (it.k == Val::LIST && it.list) items = *it.list;
                else if (it.k == Val::DICT || it.k == Val::NS) {
                    if (it.dict) for (const auto& kv : *it.dict) items.push_back(v_str(kv.first));
                } else if (it.k == Val::STR) {
                    for (char c : it.s) items.push_back(v_str(std::string(1, c)));
                }
                const long long L = static_cast<long long>(items.size());
                for (long long i = 0; i < L; ++i) {
                    scopes.emplace_back();
                    VDict loopd;
                    loopd.emplace_back("index0", v_int(i));
                    loopd.emplace_back("index", v_int(i + 1));
                    loopd.emplace_back("first", v_bool(i == 0));
                    loopd.emplace_back("last", v_bool(i == L - 1));
                    loopd.emplace_back("length", v_int(L));
                    set_var("loop", v_dict(std::move(loopd)));
                    const Val& item = items[static_cast<size_t>(i)];
                    if (n.vars.size() == 1) {
                        set_var(n.vars[0], item);
                    } else {
                        const VList* vals = nullptr;
                        if (item.k == Val::LIST && item.list) vals = item.list.get();
                        for (size_t vi = 0; vi < n.vars.size(); ++vi) {
                            Val vv;
                            if (vals && vi < vals->size()) vv = (*vals)[vi];
                            set_var(n.vars[vi], vv);
                        }
                    }
                    try { out += render_block(n.body); }
                    catch (...) { scopes.pop_back(); throw; }
                    scopes.pop_back();
                }
                if (L == 0 && n.has_else) out += render_block(n.else_body);
                break;
            }
            case Node::SET: {
                Val v = eval(n.e);
                if (n.path.size() == 1) {
                    set_var(n.path[0], v);
                } else {
                    Val cur = resolve(n.path[0]);
                    for (size_t i = 1; i + 1 < n.path.size(); ++i) {
                        cur = getattr_val(cur, n.path[i]);
                    }
                    if (cur.k != Val::NS && cur.k != Val::DICT)
                        throw std::runtime_error("jinja: cannot set attribute of non-mapping");
                    std::string key = n.path.back();
                    bool found = false;
                    for (auto& kv : *cur.dict) if (kv.first == key) { kv.second = v; found = true; break; }
                    if (!found) cur.dict->emplace_back(key, v);
                }
                break;
            }
            case Node::MACRO: {
                Val m; m.k = Val::MACRO;
                m.macro = std::make_shared<MacroData>();
                m.macro->name = n.name;
                m.macro->params = n.vars;
                m.macro->defaults = n.defaults;
                m.macro->body = std::make_shared<Block>(n.body);
                set_var(n.name, m);
                break;
            }
        }
    }
};

// ---------- Лексер шаблона ----------
struct TTok {
    enum Kind { TEXT, VAR, STMT } kind;
    std::string content;
};

std::string strip_tag_ws(const std::string& s) { return trim_copy(s); }

std::string find_keyword(const std::string& content) {
    size_t i = 0;
    while (i < content.size() && (content[i] == ' ' || content[i] == '\t')) ++i;
    size_t j = i;
    while (j < content.size() && is_id_char(content[j])) ++j;
    return content.substr(i, j - i);
}

std::vector<TTok> lex_template(const std::string& src) {
    std::vector<TTok> out;
    std::string pending;
    auto apply_left = [&](bool left_trim, bool lstrip, bool is_block) {
        if (left_trim) {
            while (!pending.empty() && is_ws(pending.back())) pending.pop_back();
        } else if (lstrip && is_block) {
            // снять пробелы/табы от начала строки, если до тега только они
            size_t nl = pending.find_last_of('\n');
            size_t start = (nl == std::string::npos) ? 0 : nl + 1;
            bool only_ws = true;
            for (size_t k = start; k < pending.size(); ++k)
                if (pending[k] != ' ' && pending[k] != '\t') { only_ws = false; break; }
            if (only_ws) pending.erase(start);
        }
    };
    auto flush_pending = [&]() {
        if (!pending.empty()) {
            out.push_back({TTok::TEXT, pending});
            pending.clear();
        }
    };
    size_t i = 0, n = src.size();
    while (i < n) {
        size_t p2 = src.find("{{", i);
        size_t p3 = src.find("{%", i);
        size_t pc = src.find("{#", i);
        size_t pos = std::string::npos;
        int kind = 0;
        for (auto pr : {std::make_pair(p2, 1), std::make_pair(p3, 2), std::make_pair(pc, 3)}) {
            if (pr.first != std::string::npos && (pos == std::string::npos || pr.first < pos)) {
                pos = pr.first; kind = pr.second;
            }
        }
        if (pos == std::string::npos) { pending += src.substr(i); break; }
        pending += src.substr(i, pos - i);
        bool left_trim = (pos + 2 < n && src[pos + 2] == '-');
        size_t content_start = pos + 2 + (left_trim ? 1 : 0);
        const char* close_delim = (kind == 1) ? "}}" : (kind == 2 ? "%}" : "#}");
        // ищем закрывающий делимитер, игнорируя строки в выражениях/тегах
        size_t j = content_start;
        char in_str = 0;
        size_t close_pos = std::string::npos;
        while (j + 1 < n) {
            char c = src[j];
            if (in_str) {
                if (c == '\\' && j + 1 < n) { j += 2; continue; }
                if (c == in_str) in_str = 0;
                ++j; continue;
            }
            if (kind != 3 && (c == '\'' || c == '"')) { in_str = c; ++j; continue; }
            if (c == close_delim[0] && src[j + 1] == close_delim[1]) { close_pos = j; break; }
            ++j;
        }
        if (close_pos == std::string::npos) { pending += src.substr(pos); break; }
        bool right_trim = (close_pos > content_start && src[close_pos - 1] == '-');
        size_t content_end = close_pos - (right_trim ? 1 : 0);
        std::string content = strip_tag_ws(src.substr(content_start, content_end - content_start));
        apply_left(left_trim, true, kind != 1);
        if (kind != 3) {
            flush_pending();
            out.push_back({kind == 1 ? TTok::VAR : TTok::STMT, content});
        } else {
            // комментарий: текст до него уже в pending; после комментария trim применяется к следующему тексту
            flush_pending();
        }
        i = close_pos + 2;
        if (right_trim) {
            while (i < n && is_ws(src[i])) ++i;
        } else if (kind != 1) {  // trim_blocks: удалить первый перевод строки после блока/комментария
            if (i < n && src[i] == '\r' && i + 1 < n && src[i + 1] == '\n') i += 2;
            else if (i < n && src[i] == '\n') i += 1;
        }
    }
    flush_pending();
    return out;
}

// ---------- Парсер шаблона ----------
struct TmplParser {
    std::vector<TTok> toks;
    size_t pos = 0;
    explicit TmplParser(std::vector<TTok> t) : toks(std::move(t)) {}
    bool at_stmt(const char* kw) const {
        return pos < toks.size() && toks[pos].kind == TTok::STMT && find_keyword(toks[pos].content) == kw;
    }
    bool at_any_stmt() const { return pos < toks.size() && toks[pos].kind == TTok::STMT; }
    std::shared_ptr<Expr> parse_expr(const std::string& s) {
        ExprParser p(s);
        return p.parse();
    }
    static size_t split_top_commas(const std::string& s, std::vector<std::string>& out) {
        int depth = 0; char in_str = 0; size_t st = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            char c = s[i];
            if (in_str) {
                if (c == '\\') { ++i; continue; }
                if (c == in_str) in_str = 0;
                continue;
            }
            if (c == '\'' || c == '"') { in_str = c; continue; }
            if (c == '(' || c == '[' || c == '{') ++depth;
            else if (c == ')' || c == ']' || c == '}') --depth;
            else if (c == ',' && depth == 0) { out.push_back(trim_copy(s.substr(st, i - st))); st = i + 1; }
        }
        std::string tail = trim_copy(s.substr(st));
        if (!tail.empty()) out.push_back(tail);
        return out.size();
    }
    static size_t find_top_eq(const std::string& s, size_t start = 0) {
        int depth = 0; char in_str = 0;
        for (size_t i = start; i < s.size(); ++i) {
            char c = s[i];
            if (in_str) {
                if (c == '\\') { ++i; continue; }
                if (c == in_str) in_str = 0;
                continue;
            }
            if (c == '\'' || c == '"') { in_str = c; continue; }
            if (c == '(' || c == '[' || c == '{') ++depth;
            else if (c == ')' || c == ']' || c == '}') --depth;
            else if (c == '=' && depth == 0) {
                if (i + 1 < s.size() && s[i + 1] == '=') { ++i; continue; }
                if (i > 0 && (s[i - 1] == '!' || s[i - 1] == '<' || s[i - 1] == '>' || s[i - 1] == '=')) continue;
                return i;
            }
        }
        return std::string::npos;
    }
    Block parse_nodes(const std::unordered_set<std::string>& stops) {
        Block block;
        while (pos < toks.size()) {
            const TTok& t = toks[pos];
            if (t.kind == TTok::TEXT) {
                auto n = std::make_shared<Node>(); n->k = Node::TEXT; n->text = t.content;
                block.push_back(n); ++pos; continue;
            }
            if (t.kind == TTok::VAR) {
                auto n = std::make_shared<Node>(); n->k = Node::OUT; n->e = parse_expr(t.content);
                block.push_back(n); ++pos; continue;
            }
            // STMT
            std::string kw = find_keyword(t.content);
            if (stops.count(kw)) return block;
            if (kw == "generation" || kw == "endgeneration") { ++pos; continue; }
            if (kw == "if") {
                auto n = std::make_shared<Node>(); n->k = Node::IF;
                std::string cond_src = trim_copy(t.content.substr(2));
                ++pos;
                auto body = parse_nodes({"elif", "else", "endif"});
                n->branches.emplace_back(parse_expr(cond_src), body);
                while (at_stmt("elif")) {
                    std::string es = trim_copy(toks[pos].content.substr(4));
                    ++pos;
                    auto eb = parse_nodes({"elif", "else", "endif"});
                    n->branches.emplace_back(parse_expr(es), eb);
                }
                if (at_stmt("else")) {
                    ++pos;
                    n->else_body = parse_nodes({"endif"});
                    n->has_else = true;
                }
                if (!at_stmt("endif")) throw std::runtime_error("jinja: missing endif");
                ++pos;
                block.push_back(n); continue;
            }
            if (kw == "for") {
                auto n = std::make_shared<Node>(); n->k = Node::FOR;
                std::string rest = trim_copy(t.content.substr(3));
                size_t inp = rest.find(" in ");
                if (inp == std::string::npos) throw std::runtime_error("jinja: bad for statement");
                std::string vars_s = trim_copy(rest.substr(0, inp));
                std::string iter_s = trim_copy(rest.substr(inp + 4));
                // отрезать возможный 'if' в for? не используется
                std::vector<std::string> vars;
                split_top_commas(vars_s, vars);
                for (const auto& v : vars) n->vars.push_back(trim_copy(v));
                n->e = parse_expr(iter_s);
                ++pos;
                n->body = parse_nodes({"else", "endfor"});
                if (at_stmt("else")) { ++pos; n->else_body = parse_nodes({"endfor"}); n->has_else = true; }
                if (!at_stmt("endfor")) throw std::runtime_error("jinja: missing endfor");
                ++pos;
                block.push_back(n); continue;
            }
            if (kw == "set") {
                auto n = std::make_shared<Node>(); n->k = Node::SET;
                std::string rest = trim_copy(t.content.substr(3));
                size_t eq = find_top_eq(rest);
                if (eq == std::string::npos) throw std::runtime_error("jinja: bad set");
                std::string lhs = trim_copy(rest.substr(0, eq));
                std::string rhs = trim_copy(rest.substr(eq + 1));
                // разбить lhs по '.'
                size_t s0 = 0;
                while (true) {
                    size_t d = lhs.find('.', s0);
                    if (d == std::string::npos) { n->path.push_back(trim_copy(lhs.substr(s0))); break; }
                    n->path.push_back(trim_copy(lhs.substr(s0, d - s0)));
                    s0 = d + 1;
                }
                n->e = parse_expr(rhs);
                ++pos;
                block.push_back(n); continue;
            }
            if (kw == "macro") {
                auto n = std::make_shared<Node>(); n->k = Node::MACRO;
                std::string rest = trim_copy(t.content.substr(5));
                size_t lp = rest.find('(');
                size_t rp = rest.rfind(')');
                if (lp == std::string::npos || rp == std::string::npos || rp < lp)
                    throw std::runtime_error("jinja: bad macro");
                n->name = trim_copy(rest.substr(0, lp));
                std::string params_s = rest.substr(lp + 1, rp - lp - 1);
                std::vector<std::string> ps;
                split_top_commas(params_s, ps);
                for (const auto& p : ps) {
                    size_t eq = find_top_eq(p);
                    if (eq == std::string::npos) {
                        n->vars.push_back(trim_copy(p));
                        n->defaults.push_back(nullptr);
                    } else {
                        n->vars.push_back(trim_copy(p.substr(0, eq)));
                        n->defaults.push_back(parse_expr(trim_copy(p.substr(eq + 1))));
                    }
                }
                ++pos;
                n->body = parse_nodes({"endmacro"});
                if (!at_stmt("endmacro")) throw std::runtime_error("jinja: missing endmacro");
                ++pos;
                block.push_back(n); continue;
            }
            throw std::runtime_error("jinja: unknown statement '" + t.content + "'");
        }
        return block;
    }
};

}  // namespace

std::string jinja_render(const std::string& tmpl, const JinjaInput& ctx) {
    auto toks = lex_template(tmpl);
    TmplParser parser(std::move(toks));
    Block root = parser.parse_nodes({});
    Interp in;
    in.init_globals();
    for (const auto& kv : ctx.dict) in.set_var(kv.first, from_input(kv.second));
    return in.render_block(root);
}

}  // namespace zeus
