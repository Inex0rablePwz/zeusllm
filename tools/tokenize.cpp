// zeus-tokenize — кодирование/декодирование текста токенизатором ZeusLLM из GGUF.
//   zeus-tokenize <model.gguf> "текст"      -> печатает id через пробел
//   zeus-tokenize <model.gguf> --decode 1 2 3
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "zeus/gguf.hpp"
#include "zeus/tokenizer.hpp"

using namespace zeus;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: zeus-tokenize <model.gguf> <text|--decode id...>\n");
        return 2;
    }
    try {
        GgufFile f(argv[1]);
        Tokenizer tok(f);
        if (std::string(argv[2]) == "--decode") {
            std::vector<int> ids;
            for (int i = 3; i < argc; ++i) ids.push_back(std::stoi(argv[i]));
            std::string text = tok.decode(ids);
            std::fwrite(text.data(), 1, text.size(), stdout);
            std::fputc('\n', stdout);
            return 0;
        }
        std::string text;
        if (std::string(argv[2]) == "--stdin") {
            char buf[65536];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof(buf), stdin)) > 0) text.append(buf, n);
        } else {
            for (int i = 2; i < argc; ++i) {
                if (i > 2) text += ' ';
                text += argv[i];
            }
        }
        auto ids = tok.encode(text);
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? " " : "", ids[i]);
        std::printf("\n# n=%zu\n", ids.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
