// zeus-gpu — GPU-декод qwen4exp (Qwen4-35B-A3B GSQ-RCO) через CUDA-рантайм ZeusLLM.
//   zeus-gpu <model.gguf> --prompt "текст" --max-new 16 [--ids-only] [--max-ctx 8192]
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <cstdlib>
#include <string>
#include <vector>

#include "zeus/cuda/qwen4_runner.hpp"

using namespace zeus;
using namespace zeus::cuda;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: zeus-gpu <model.gguf> --prompt text|--tokens \"ids\" --max-new N [--ids-only] [--max-ctx N]\n");
        return 2;
    }
    std::string path = argv[1];
    std::string prompt;
    std::vector<int> ids;
    bool have_prompt = false, ids_only = false;
    int max_new = 16, max_ctx = 8192;
    int mtp_test = 0, batch_test = 0, spec_new = 0, spec_m = 5, pf_test = 0;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--prompt" && i + 1 < argc) { prompt = argv[++i]; have_prompt = true; }
        else if (a == "--prompt-file" && i + 1 < argc) {
            std::ifstream f(argv[++i], std::ios::binary);
            if (!f) { std::fprintf(stderr, "cannot read prompt file %s\n", argv[i]); return 2; }
            prompt.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            have_prompt = true;
        }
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
        else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--mtp-test" && i + 1 < argc) mtp_test = std::stoi(argv[++i]);
        else if (a == "--batch-test" && i + 1 < argc) batch_test = std::stoi(argv[++i]);
        else if (a == "--spec" && i + 1 < argc) spec_new = std::stoi(argv[++i]);
        else if (a == "--spec-m" && i + 1 < argc) spec_m = std::stoi(argv[++i]);
        else if (a == "--pf-test" && i + 1 < argc) pf_test = std::stoi(argv[++i]);
        else if (a == "--ids-only") ids_only = true;
        else if (a == "--dflash2") {
            if (i + 1 < argc && argv[i + 1][0] != '-') setenv("ZEUS_DFLASH2", argv[++i], 1);
            else setenv("ZEUS_DFLASH2", "1", 1);
        }
    }
    if (!have_prompt) { std::fprintf(stderr, "no prompt\n"); return 2; }
    try {
        auto t0 = std::chrono::steady_clock::now();
        if (!std::getenv("ZEUS_SNAP_ROWS")) {
            const int sr = (spec_new > 0) ? spec_m : 1;
            setenv("ZEUS_SNAP_ROWS", std::to_string(sr).c_str(), 1);
        }
        Qwen4Runner runner(path, max_ctx);
        auto t1 = std::chrono::steady_clock::now();
        const auto& tok = runner.model().tokenizer();
        std::fprintf(stderr, "upload=%.0f ms vram=%.2f GiB\n", runner.upload_ms(), runner.vram_bytes() / 1073741824.0);
        (void)t0; (void)t1;
        if (ids.empty()) ids = tok.encode(prompt);
        // Выбор реализации prefill: new (по умолчанию), batch (старый step_batch<=16), seq (посимвольный step).
        auto do_prefill = [&](const std::vector<int>& toks) -> int {
            const char* pfm = std::getenv("ZEUS_PREFILL_IMPL");
            std::string mode = pfm ? pfm : (std::getenv("ZEUS_SEQ_PREFILL") ? "seq" : "new");
            if (toks.empty()) return -1;
            if (mode == "seq") {
                for (size_t i = 0; i + 1 < toks.size(); ++i) runner.step(toks[i]);
                return runner.step(toks.back());
            }
            if (mode == "batch") {
                int pf_chunk = (toks.size() > 8) ? 16 : 8;
                if (const char* ec = std::getenv("ZEUS_PREFILL_CHUNK")) pf_chunk = std::atoi(ec);
                if (pf_chunk < 1) pf_chunk = 1;
                if (pf_chunk > 16) pf_chunk = 16;
                int next = -1;
                size_t i = 0;
                while (i < toks.size()) {
                    const size_t n = std::min<size_t>(static_cast<size_t>(pf_chunk), toks.size() - i);
                    if (n == 1) {
                        next = runner.step(toks[i]);
                        ++i;
                    } else {
                        std::vector<int> chunk(toks.begin() + static_cast<long>(i), toks.begin() + static_cast<long>(i + n));
                        std::vector<int> pr = runner.step_batch(chunk);
                        next = pr.back();
                        i += n;
                    }
                }
                return next;
            }
            return runner.prefill(toks);
        };

        auto tp0 = std::chrono::steady_clock::now();
        int next = do_prefill(ids);
        auto tp1 = std::chrono::steady_clock::now();
        const double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        std::vector<int> gen;
        auto td0 = std::chrono::steady_clock::now();
        for (int i = 0; i < max_new; ++i) {
            gen.push_back(next);
            if (i + 1 < max_new) next = runner.step(next);
        }
        auto td1 = std::chrono::steady_clock::now();
        const double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        if (spec_new > 0) {
            if (spec_m < 2 || spec_m > 8) { std::fprintf(stderr, "spec-m must be 2..8\n"); return 2; }
            if (std::getenv("ZEUS_SPEC_CHECK3")) {
                runner.reset();
                std::vector<int> p1 = runner.step_batch(ids);
                std::vector<int> p2 = runner.step_batch({11751, 13});
                std::fprintf(stderr, "prefill back=%d; step_batch(2) preds=[%d %d]; continue: ", p1.back(), p2[0], p2[1]);
                int t = p2.back();
                for (int q = 0; q < 5; ++q) { t = runner.step(t); std::fprintf(stderr, "%d ", t); }
                std::fprintf(stderr, "\n");
                return 0;
            }
            runner.reset();
            std::vector<int> tok_hist = ids;
            const bool strace = std::getenv("ZEUS_SPEC_TRACE") != nullptr;
            if (strace) { std::fprintf(stderr, "[trace] prefill...\n"); std::fflush(stderr); }
            const auto tpf0 = std::chrono::steady_clock::now();
            int cur = do_prefill(ids);
            const auto tpf1 = std::chrono::steady_clock::now();
            const double pf_ms = std::chrono::duration<double, std::milli>(tpf1 - tpf0).count();
            std::fprintf(stderr, "prefill: %zu tok in %.1f ms (%.0f tok/s)\n", ids.size(), pf_ms,
                         ids.size() / std::max(1e-6, pf_ms / 1000.0));
            int pos = static_cast<int>(ids.size());
            if (strace) { std::fprintf(stderr, "[trace] prefill done cur=%d pos=%d\n", cur, pos); std::fflush(stderr); }
            const int df2_min = std::getenv("ZEUS_DF2_MIN_PROMPT") ? std::atoi(std::getenv("ZEUS_DF2_MIN_PROMPT")) : 128;
            const bool use_df2 = runner.dflash2_active() &&
                                 (std::getenv("ZEUS_DF2_FORCE") != nullptr || static_cast<int>(ids.size()) >= df2_min);
            // draft catch-up по промпту
            if (!use_df2)
                for (int p = 0; p < pos; ++p) {
                    if (strace) { std::fprintf(stderr, "[trace] catchup p=%d\n", p); std::fflush(stderr); }
                    runner.draft_step(tok_hist[p], p, p == 0 ? 0 : 1);
                }
            if (strace) { std::fprintf(stderr, "[trace] catchup done\n"); std::fflush(stderr); }
            std::vector<int> out;
            out.push_back(cur);
            int rounds = 0, accepted_total = 0, drafted_total = 0;
            double t_draft = 0, t_verify = 0, t_rollback = 0;
            auto ts0 = std::chrono::steady_clock::now();
            while (static_cast<int>(out.size()) < spec_new) {
                const int M = spec_m;
                auto ta = std::chrono::steady_clock::now();
                if (strace) { std::fprintf(stderr, "[trace] round %d draft...\n", rounds); std::fflush(stderr); }
                std::vector<int> drafts;
                drafts.reserve(M - 1);
                if (use_df2) {
                    runner.dflash2_draft(cur, pos, M - 1, drafts);
                } else {
                    int d = runner.draft_step(cur, pos, 1);
                    drafts.push_back(d);
                    for (int j = 1; j < M - 1; ++j) { d = runner.draft_step(d, pos + j, 2); drafts.push_back(d); }
                }
                auto tb = std::chrono::steady_clock::now();
                if (strace) { std::fprintf(stderr, "[trace] drafts done\n"); std::fflush(stderr); }
                std::vector<int> batch;
                batch.push_back(cur);
                for (int x : drafts) batch.push_back(x);
                std::vector<int> vp = runner.step_batch(batch);
                auto tc = std::chrono::steady_clock::now();
                if (strace) { std::fprintf(stderr, "[trace] verify done\n"); std::fflush(stderr); }
                int a = 0;
                while (a < M - 1 && drafts[a] == vp[a]) ++a;
                const int keep = 1 + a;
                const int bonus = vp[a];
                if (std::getenv("ZEUS_SPEC_DEBUG")) {
                    std::fprintf(stderr, "[round %d] pos=%d cur=%d drafts=[", rounds, pos, cur);
                    for (int x : drafts) std::fprintf(stderr, "%d ", x);
                    std::fprintf(stderr, "] vp=[");
                    for (int x : vp) std::fprintf(stderr, "%d ", x);
                    std::fprintf(stderr, "] a=%d keep=%d bonus=%d\n", a, keep, bonus);
                }
                for (int j = 0; j < a; ++j) out.push_back(drafts[j]);
                out.push_back(bonus);
                runner.rollback_to(keep);
                const int old_pos = pos;
                if (use_df2) {
                    runner.dflash2_add_verified(keep);
                } else {
                    tok_hist.push_back(cur);
                    for (int j = 0; j < a; ++j) tok_hist.push_back(drafts[j]);
                    for (int q = old_pos + 1; q < old_pos + keep; ++q) runner.draft_step(tok_hist[q], q, 1 | 4);
                }
                pos += keep;
                if (std::getenv("ZEUS_SPEC_CHECK") && rounds == 0) {
                    std::fprintf(stderr, "[check] after rollback(keep=%d), single steps from bonus=%d:\n", keep, bonus);
                    int t = bonus;
                    for (int q = 0; q < 5; ++q) { t = runner.step(t); std::fprintf(stderr, "  step-> %d\n", t); }
                    std::fprintf(stderr, "[check] done\n");
                    return 0;
                }
                auto td = std::chrono::steady_clock::now();
                t_draft += std::chrono::duration<double, std::milli>(tb - ta).count();
                t_verify += std::chrono::duration<double, std::milli>(tc - tb).count();
                t_rollback += std::chrono::duration<double, std::milli>(td - tc).count();
                cur = bonus;
                rounds++;
                accepted_total += a;
                drafted_total += M - 1;
            }
            auto ts1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            if (ids_only) { for (int t : out) std::printf("%d ", t); std::printf("\n"); }
            else std::printf("%s\n", tok.decode(out).c_str());
            std::fprintf(stderr, "spec(m=%d): %zu tok in %.1f ms = %.1f tok/s; rounds=%d accept=%d/%d (%.0f%%), avg_keep=%.2f\n",
                         spec_m, out.size(), ms, out.size() / (ms / 1000.0), rounds, accepted_total, drafted_total,
                         100.0 * accepted_total / std::max(1, drafted_total), (double)out.size() / std::max(1, rounds));
            std::fprintf(stderr, "  per-round ms: draft=%.1f verify=%.1f rollback+fix=%.1f (rounds=%d)\n",
                         t_draft / std::max(1, rounds), t_verify / std::max(1, rounds), t_rollback / std::max(1, rounds), rounds);
            return 0;
        }
        if (pf_test > 0) {
            // Parity нового prefill: seq step по ids + продолжение vs prefill(ids) + продолжение.
            runner.reset();
            std::vector<int> seq_preds;
            for (size_t i = 0; i < ids.size(); ++i) seq_preds.push_back(runner.step(ids[i]));
            std::vector<int> seq_cont;
            int cs = seq_preds.back();
            seq_cont.push_back(cs);
            for (int i = 0; i < pf_test; ++i) { cs = runner.step(cs); seq_cont.push_back(cs); }

            runner.reset();
            const auto tp0 = std::chrono::steady_clock::now();
            int pn = runner.prefill(ids);
            const auto tp1 = std::chrono::steady_clock::now();
            std::vector<int> pf_cont;
            pf_cont.push_back(pn);
            int cp = pn;
            for (int i = 0; i < pf_test; ++i) { cp = runner.step(cp); pf_cont.push_back(cp); }

            const double pf_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            bool ok = (pn == seq_preds.back()) && (pf_cont == seq_cont);
            std::printf("seq last pred: %d, prefill pred: %d (%s)\n", seq_preds.back(), pn,
                        pn == seq_preds.back() ? "OK" : "MISMATCH");
            std::printf("seq cont: ");
            for (int t : seq_cont) std::printf("%d ", t);
            std::printf("\npf  cont: ");
            for (int t : pf_cont) std::printf("%d ", t);
            std::printf("\n%s\n", ok ? "MATCH" : "MISMATCH");
            std::fprintf(stderr, "pf-test: prefill %zu tok in %.1f ms (%.0f tok/s) %s\n", ids.size(), pf_ms,
                         ids.size() / std::max(1e-6, pf_ms / 1000.0), ok ? "MATCH" : "MISMATCH");
            return ok ? 0 : 1;
        }
        if (batch_test > 0) {
            // Сверка батчевого forward (M токенов) с последовательным: предсказания по каждому токену + продолжение.
            runner.reset();
            std::vector<int> seq_preds;
            for (size_t i = 0; i < ids.size(); ++i) seq_preds.push_back(runner.step(ids[i]));
            std::printf("seq preds: ");
            for (int t : seq_preds) std::printf("%d ", t);
            std::printf("\n");
            runner.reset();
            std::vector<int> bpreds = runner.step_batch(ids);
            std::printf("batch preds: ");
            for (int t : bpreds) std::printf("%d ", t);
            std::printf("%s\n", bpreds == seq_preds ? "MATCH" : "MISMATCH");
            std::vector<int> cont;
            int cur = bpreds.back();
            cont.push_back(cur);
            for (int i = 0; i < batch_test; ++i) { cur = runner.step(cur); cont.push_back(cur); }
            std::printf("continue after batch: ");
            for (int t : cont) std::printf("%d ", t);
            std::printf("\n");
            return bpreds == seq_preds ? 0 : 1;
        }
        if (mtp_test > 0) {
            // MTP: catch-up драфта по промпту, затем цепочка драфтов vs жадная цель
            runner.reset();
            int next = -1;
            for (size_t i = 0; i < ids.size(); ++i) next = runner.step(ids[i]);
            const int n = (int)ids.size();
            int dp_last = -1;
            for (int p = 0; p < n; ++p) dp_last = runner.draft_step(ids[p], p, p == 0 ? 0 : 1);
            std::printf("MTP catch-up: draft@prompt-end=%d target_next=%d %s\n", dp_last, next,
                        dp_last == next ? "MATCH" : "miss");
            std::vector<int> preds, gts;
            int cur = next;
            for (int j = 0; j < mtp_test; ++j) {
                int pred = runner.draft_step(cur, n + j, j == 0 ? 1 : 2);
                preds.push_back(pred);
                cur = pred;
            }
            int g = next;
            for (int j = 0; j < mtp_test; ++j) { g = runner.step(g); gts.push_back(g); }
            int match = 0, prefix = 0;
            bool prefix_ok = true;
            std::printf("MTP chain: ");
            for (int j = 0; j < mtp_test; ++j) {
                bool m = preds[j] == gts[j];
                if (m) match++;
                if (prefix_ok && m) prefix++; else prefix_ok = false;
                std::printf("[%d draft=%d target=%d %s] ", j, preds[j], gts[j], m ? "OK" : "X");
            }
            std::printf("\nMTP acceptance: %d/%d tokens, accepted-prefix=%d\n", match, mtp_test, prefix);
            std::printf("target: ");
            for (int t : gts) std::printf("%d ", t);
            std::printf("\ndraft:  ");
            for (int t : preds) std::printf("%d ", t);
            std::printf("\n");
            return 0;
        }
        if (ids_only) {
            for (int t : gen) std::printf("%d ", t);
            std::printf("\n");
        } else {
            std::printf("%s\n", tok.decode(gen).c_str());
        }
        std::fprintf(stderr, "prompt=%zu tok prefill=%.1f ms (%.0f tok/s) decode=%zu tok %.1f ms (%.1f tok/s)\n",
                     ids.size(), prefill_ms, ids.size() / (prefill_ms / 1000.0), gen.size(), decode_ms,
                     gen.size() / (decode_ms / 1000.0));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
