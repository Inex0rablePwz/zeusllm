// zeus-glimmer — CLI для Muse Glimmer 1.5 30B (muse-glimmer, GGUF, sm_86).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "zeus/cuda/glimmer_runner.hpp"
#include "zeus/gguf.hpp"
#include "zeus/jinja.hpp"
#include "zeus/tokenizer.hpp"
#include <ctime>

using namespace zeus;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr,
                     "usage: zeus-glimmer <model.gguf> (--prompt TEXT | --prompt-file FILE | --tokens \"id id ...\")\n"
                     "       [--max-new N] [--max-ctx N] [--ids-only] [--chat] [--system TEXT]\n"
                     "       [--reasoning-effort low|medium|high|xhigh] [--current-date YYYY-MM-DD] [--logits-file FILE]\n"
                     "       [--draft-gguf FILE] [--spec]\n");
        return 2;
    }
    const std::string path = argv[1];
    std::string prompt;
    std::vector<int> ids;
    bool have_prompt = false, ids_only = false, chat = false, encode_chat = false;
    int max_new = 32, max_ctx = 8192;
    std::string logits_file, system_prompt, reasoning_effort, current_date, draft_gguf;
    bool force_spec = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--prompt" && i + 1 < argc) { prompt = argv[++i]; have_prompt = true; }
        else if (a == "--prompt-file" && i + 1 < argc) {
            std::ifstream f(argv[++i], std::ios::binary);
            if (!f) { std::fprintf(stderr, "cannot read %s\n", argv[i]); return 2; }
            prompt.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            have_prompt = true;
        } else if (a == "--tokens" && i + 1 < argc) {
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
        else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--ids-only") ids_only = true;
        else if (a == "--chat") chat = true;
        else if (a == "--encode-chat") encode_chat = true;
        else if (a == "--system" && i + 1 < argc) system_prompt = argv[++i];
        else if (a == "--reasoning-effort" && i + 1 < argc) reasoning_effort = argv[++i];
        else if (a == "--current-date" && i + 1 < argc) current_date = argv[++i];
        else if (a == "--logits-file" && i + 1 < argc) logits_file = argv[++i];
        else if (a == "--draft-gguf" && i + 1 < argc) draft_gguf = argv[++i];
        else if (a == "--spec") force_spec = true;
    }
    if (!have_prompt) { std::fprintf(stderr, "no prompt\n"); return 2; }
    if (encode_chat) {
        try {
            GgufFile f(path);
            Tokenizer tok(f);
            const std::string tmpl = f.get_string("tokenizer.chat_template", "");
            std::string bos;
            if (tok.special().bos >= 0) bos = tok.decode_one(tok.special().bos);
            JinjaInput ctx = JinjaInput::dict_of();
            JinjaInput list = JinjaInput::list_of();
            auto add = [&](const std::string& role, const std::string& content) {
                JinjaInput msg = JinjaInput::dict_of();
                msg.set("role", JinjaInput::str(role));
                msg.set("content", JinjaInput::str(content));
                list.list.push_back(std::move(msg));
            };
            if (!system_prompt.empty()) add("system", system_prompt);
            add("user", prompt);
            ctx.set("messages", std::move(list));
            ctx.set("add_generation_prompt", JinjaInput::boolean(true));
            ctx.set("bos_token", JinjaInput::str(bos));
            if (!reasoning_effort.empty()) ctx.set("reasoning_effort", JinjaInput::str(reasoning_effort));
            std::string date = current_date;
            if (date.empty()) {
                std::time_t t = std::time(nullptr);
                std::tm tmv{};
                gmtime_r(&t, &tmv);
                char buf[32];
                std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tmv);
                date = buf;
            }
            ctx.set("current_date", JinjaInput::str(date));
            const std::string text = jinja_render(tmpl, ctx);
            auto ids = tok.encode_special(text);
            for (int id : ids) std::printf("%d ", id);
            std::printf("\n");
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
    }
    try {
        cuda::GlimmerRunner runner(path, max_ctx, draft_gguf);
        const Tokenizer& tok = runner.tokenizer();
        std::fprintf(stderr, "upload=%.0f ms vram=%.2f GiB max_ctx=%d draft=%d\n", runner.upload_ms(),
                     runner.vram_bytes() / 1073741824.0, runner.max_ctx(), runner.has_draft() ? 1 : 0);
        (void)force_spec;
        if (ids.empty()) {
            if (chat) {
                std::vector<std::pair<std::string, std::string>> msgs;
                if (!system_prompt.empty()) msgs.emplace_back("system", system_prompt);
                msgs.emplace_back("user", prompt);
                ids = runner.chat_ids(msgs, true, reasoning_effort, current_date);
            }
            else {
                ids = tok.encode(prompt);
                if (tok.special().bos >= 0) ids.insert(ids.begin(), tok.special().bos);
            }
        }
        if (ids.empty()) { std::fprintf(stderr, "empty prompt\n"); return 2; }
        std::vector<float> logits;
        auto t0 = std::chrono::steady_clock::now();
        int pred = runner.prefill_logits(ids, logits);
        auto t1 = std::chrono::steady_clock::now();
        if (!logits_file.empty()) {
            FILE* fp = std::fopen(logits_file.c_str(), "wb");
            if (fp) { std::fwrite(logits.data(), sizeof(float), logits.size(), fp); std::fclose(fp); }
        }
        std::vector<int> out;
        out.push_back(pred);
        int rounds = 0;
        double tp_prefix = 0, tp_propose = 0, tp_verify = 0, tp_append = 0;
        auto now_ms = []() {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        if (runner.has_draft() && max_new > 1) {
            double x0 = now_ms();
            runner.draft_prefix();
            tp_prefix += now_ms() - x0;
            int cur = pred;
            int remaining = max_new - 1;
            bool stopped = (cur == 200001 || cur == 200008);
            while (remaining > 0 && !stopped) {
                double a0 = now_ms();
                std::vector<int> draft = runner.draft_propose(cur);
                double a1 = now_ms();
                tp_propose += a1 - a0;
                std::vector<int> target;
                runner.verify_batch(draft, target);
                double a2 = now_ms();
                tp_verify += a2 - a1;
                const int base_pos = runner.pos();
                const bool dspec = std::getenv("GLIMMER_DEBUG_SPEC") != nullptr;
                if (dspec) {
                    std::fprintf(stderr, "[spec r=%d pos=%d] draft:", rounds, base_pos);
                    for (int z = 0; z < 16; ++z) std::fprintf(stderr, " %d", draft[z]);
                    std::fprintf(stderr, " | target:");
                    for (int z = 0; z < 16; ++z) std::fprintf(stderr, " %d", target[z]);
                    std::fprintf(stderr, "\n");
                }
                int k = 0;
                for (int i = 0; i < 16 && remaining > 0; ++i) {
                    const int nxt = target[i];
                    out.push_back(nxt);
                    cur = nxt;
                    --remaining;
                    ++k;
                    if (nxt == 200001 || nxt == 200008 || remaining == 0) { stopped = true; break; }
                    if (i == 15 || nxt != draft[i + 1]) break;
                }
                runner.advance_pos(k);
                if (dspec) std::fprintf(stderr, "[spec r=%d accepted k=%d]\n", rounds, k);
                ++rounds;
                if (!stopped) {
                    double a3 = now_ms();
                    runner.draft_append(base_pos, k);
                    tp_append += now_ms() - a3;
                }
            }
        } else {
            for (int i = 1; i < max_new; ++i) {
                pred = runner.step(pred);
                out.push_back(pred);
            }
        }
        auto t2 = std::chrono::steady_clock::now();
        const double pms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double dms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const int ngen = static_cast<int>(out.size()) - 1;
        std::fprintf(stderr, "prompt=%zu tok prefill=%.1f ms (%.0f tok/s) decode=%d tok %.1f ms (%.1f tok/s)",
                     ids.size(), pms, ids.size() / (pms / 1000.0), ngen, dms,
                     (ngen > 0) ? (ngen / (dms / 1000.0)) : 0.0);
        if (rounds) std::fprintf(stderr, " rounds=%d tau=%.2f", rounds, ngen / (double)rounds);
        if (rounds) std::fprintf(stderr, " [prefix=%.0f propose=%.0f verify=%.0f append=%.0f ms]",
                                 tp_prefix, tp_propose, tp_verify, tp_append);
        std::fprintf(stderr, "\n");
        if (ids_only) {
            for (int t : out) std::printf("%d ", t);
            std::printf("\n");
        } else {
            std::printf("%s\n", tok.decode(out).c_str());
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
