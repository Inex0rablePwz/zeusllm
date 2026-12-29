// ZeusLLM — минимальный интерпретатор Jinja2-подмножества для чат-шаблонов GGUF.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace zeus {

struct JinjaInput {
    enum Kind { NONE, BOOL, INT, FLOAT, STR, LIST, DICT };
    Kind kind = NONE;
    bool b = false;
    long long i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JinjaInput> list;
    std::vector<std::pair<std::string, JinjaInput>> dict;

    static JinjaInput none() { return JinjaInput(); }
    static JinjaInput boolean(bool v) { JinjaInput x; x.kind = BOOL; x.b = v; return x; }
    static JinjaInput integer(long long v) { JinjaInput x; x.kind = INT; x.i = v; return x; }
    static JinjaInput number(double v) { JinjaInput x; x.kind = FLOAT; x.d = v; return x; }
    static JinjaInput str(std::string v) { JinjaInput x; x.kind = STR; x.s = std::move(v); return x; }
    static JinjaInput list_of() { JinjaInput x; x.kind = LIST; return x; }
    static JinjaInput dict_of() { JinjaInput x; x.kind = DICT; return x; }
    JinjaInput& set(const std::string& key, JinjaInput v) {
        for (auto& kv : dict) if (kv.first == key) { kv.second = std::move(v); return kv.second; }
        dict.emplace_back(key, std::move(v));
        return dict.back().second;
    }
};

// Рендер Jinja-шаблона с контекстом. trim_blocks/lstrip_blocks включены, автоэкранирования нет.
std::string jinja_render(const std::string& tmpl, const JinjaInput& ctx);

}  // namespace zeus
