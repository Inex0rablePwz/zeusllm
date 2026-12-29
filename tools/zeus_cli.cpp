// zeus-cli — CPU-генерация текста (жадная) через модель ZeusLLM.
//   zeus-cli <model.gguf> --prompt "текст" --max-new 16
//   zeus-cli <model.gguf> --tokens "1 2 3" --max-new 16
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "zeus/model.hpp"

using namespace zeus;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: zeus-cli <model.gguf> [--prompt text | --tokens \"id ...\"] [--max-new N] [--ids-only]\n");
        return 2;
    }
    std::string path = argv[1];
    std::string prompt;
    std::vector<int> ids;
    bool have_prompt = false, ids_only = false;
    int max_new = 16;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--prompt" && i + 1 < argc) { prompt = argv[++i]; have_prompt = true; }
        else if (a == "--tokens" && i + 1 < argc) {
            std::string s = argv[++i];
            size_t p = 0;
            while (p < s.size()) {
                size_t q = s.find_first_of(" ,", p);
                if (q == std::string::npos) q = s.size();
                if (q > p) ids.push_back(std::stoi(s.substr(p, q - p)));
                p = q + 1;
            }
            have_prompt = true;
        } else if (a == "--max-new" && i + 1 < argc) max_new = std::stoi(argv[++i]);
        else if (a == "--ids-only") ids_only = true;
    }
    try {
        auto t0 = std::chrono::steady_clock::now();
        Model model(path);
        auto t1 = std::chrono::steady_clock::now();
        const auto& cfg = model.config();
        std::fprintf(stderr, "arch=%s layers=%d embd=%d heads=%d/%d ff=%d vocab=%d load=%.0f ms\n",
                     cfg.arch.c_str(), cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.n_ff, cfg.vocab,
                     std::chrono::duration<double, std::milli>(t1 - t0).count());
        if (have_prompt && ids.empty()) ids = model.tokenizer().encode(prompt);
        if (!have_prompt) {
            std::fprintf(stderr, "no prompt\n");
            return 2;
        }
        Session s = model.new_session();
        std::vector<float> logits;
        for (int t : ids) logits = model.step(s, t);
        auto decode_ids = [&](const std::vector<int>& all) { return model.tokenizer().decode(all); };
        std::vector<int> gen;
        auto tg0 = std::chrono::steady_clock::now();
        for (int i = 0; i < max_new; ++i) {
            int best = 0;
            for (int j = 1; j < static_cast<int>(logits.size()); ++j) {
                if (logits[j] > logits[best]) best = j;
            }
            gen.push_back(best);
            if (best == model.tokenizer().special().eos) break;
            logits = model.step(s, best);
        }
        auto tg1 = std::chrono::steady_clock::now();
        if (ids_only) {
            for (int t : gen) std::printf("%d ", t);
            std::printf("\n");
        } else {
            std::printf("%s", decode_ids(gen).c_str());
            std::printf("\n");
            std::fprintf(stderr, "generated %zu tokens in %.0f ms (%.1f ms/tok)\n", gen.size(),
                         std::chrono::duration<double, std::milli>(tg1 - tg0).count(),
                         std::chrono::duration<double, std::milli>(tg1 - tg0).count() / std::max<size_t>(1, gen.size()));
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
