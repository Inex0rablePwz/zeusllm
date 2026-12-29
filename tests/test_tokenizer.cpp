#include <cstdlib>
#define ZCHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); std::abort(); } } while (0)
#include <cstdio>
#include <string>
#include <vector>

#include "zeus/tokenizer.hpp"

using namespace zeus;

int main() {
    Tokenizer tok;
    // Байтовые токены (byte-level unicode): 'a','b',' ', русская 'п' (d0 bf -> два байтовых символа)
    const std::string SPACE = "\xC4\xA0";  // U+0120 = байт 0x20 в GPT-2 byte-level
    tok.add_token("a", 0);
    tok.add_token("b", 1);
    tok.add_token(SPACE, 2);
    tok.add_token("ab", 3);
    tok.add_token(SPACE + "a", 4);
    tok.add_token("ab" + SPACE + "a", 5);
    tok.add_merge("a", "b", 0);
    tok.add_merge(SPACE, "a", 1);
    tok.add_merge("ab", SPACE + "a", 2);

    // "ab a": pretokenize -> ["ab", " a"] -> [3, 4]
    auto ids = tok.encode("ab a");
    ZCHECK((ids == std::vector<int>{3, 4}));
    // merry: "aba" -> "ab"+"a" (merge 'ab' раньше 'a'+'b')
    auto ids2 = tok.encode("aba");
    ZCHECK((ids2 == std::vector<int>{3, 0}));

    // decode
    ZCHECK(tok.decode({3, 4}) == "ab a");
    ZCHECK(tok.decode_one(2) == " ");

    // roundtrip неизвестных байтовых символов (в словаре нет — пропуск)
    ZCHECK(tok.encode("ab a!").front() == 3);

    std::printf("test_tokenizer: OK\n");
    return 0;
}
