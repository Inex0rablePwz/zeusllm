#include <cassert>
#include <iostream>
#include <string>
#include "zeus/jinja.hpp"

int main() {
    using zeus::JinjaInput;
    JinjaInput ctx = JinjaInput::dict_of();
    ctx.set("name", JinjaInput::str("world"));
    JinjaInput items = JinjaInput::list_of();
    items.list.push_back(JinjaInput::str("a"));
    items.list.push_back(JinjaInput::str("b"));
    ctx.set("items", std::move(items));
    JinjaInput m = JinjaInput::dict_of();
    m.set("role", JinjaInput::str("user"));
    m.set("content", JinjaInput::str("hi"));
    ctx.set("msg", m);
    ctx.set("flag", JinjaInput::boolean(true));

    const std::string tmpl =
        "{%- macro wrap(x) -%}[{{ x | string | replace('!', '?') }}]{%- endmacro -%}"
        "{%- set ns = namespace(out='') -%}"
        "{%- for it in items -%}{%- set ns.out = ns.out ~ it ~ ',' -%}{%- endfor -%}"
        "{{- wrap('hi!') -}}{{ ns.out }}{{ msg.role }}={{ msg.content }}:"
        "{%- if flag and name is string %}yes{% else %}no{% endif -%}"
        "{{ 'x' if missing is defined else 'y' -}}";
    const std::string out = zeus::jinja_render(tmpl, ctx);
    const std::string want = "[hi?]a,b,user=hi:yesy";
    if (out != want) {
        std::cerr << "test_jinja failed:\n got:  " << out << "\n want: " << want << "\n";
        return 1;
    }
    std::cout << "test_jinja OK\n";
    return 0;
}
