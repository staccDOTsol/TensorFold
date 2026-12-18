// Teacher-forced argmax through llama.cpp's decode.
//
//   g++ -O2 -std=c++17 -I$LLAMA/include -I$LLAMA/ggml/include \
//     tools/fleet/llama_hash_check.cpp -L$LLAMA/build/bin -lllama -lggml -lggml-base -lggml-cpu \
//     -Wl,-rpath,$LLAMA/build/bin -pthread -o llama-hash-check
//
//   llama-hash-check model.gguf cases.txt
//
// cases.txt is one or more records:
//   <n>
//   <n input token ids>
//   <n expected next-token ids>
// A record passes when argmax of each position's logits equals the expected id.
// Exit 0 only when every record passes.

#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static bool read_n(std::istream & in, int & n, std::vector<llama_token> & ids) {
    if (!(in >> n)) return false;
    ids.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        int64_t v = 0;
        if (!(in >> v)) return false;
        ids[static_cast<size_t>(i)] = static_cast<llama_token>(v);
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s model.gguf cases.txt\n", argv[0]);
        return 2;
    }
    std::ifstream in(argv[2]);
    if (!in) {
        std::fprintf(stderr, "cannot read %s\n", argv[2]);
        return 2;
    }
    struct Case {
        std::vector<llama_token> ids;
        std::vector<llama_token> want;
    };
    std::vector<Case> cases;
    while (true) {
        int n = 0;
        Case c;
        if (!read_n(in, n, c.ids)) break;
        int m = 0;
        if (!read_n(in, m, c.want) || m != n) {
            std::fprintf(stderr, "truncated case\n");
            return 2;
        }
        cases.push_back(std::move(c));
    }
    if (cases.empty()) {
        std::fprintf(stderr, "no cases\n");
        return 2;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;

    int n_ctx = 8;
    for (const auto & c : cases) n_ctx = std::max(n_ctx, static_cast<int>(c.ids.size()) + 8);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(n_ctx);
    cp.n_batch = static_cast<uint32_t>(n_ctx);
    cp.n_ubatch = cp.n_batch;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    int passed = 0;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const auto & ids = cases[ci].ids;
        const auto & want = cases[ci].want;
        const int n = static_cast<int>(ids.size());
        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        int bad = 0;
        const int chunk = 32;
        for (int pos = 0; pos < n; pos += chunk) {
            const int take = std::min(chunk, n - pos);
            llama_batch_ext_clear(batch);
            for (int i = 0; i < take; ++i) {
                const int idx = llama_batch_ext_add_token(batch, 0, ids[static_cast<size_t>(pos + i)]);
                const llama_pos at = pos + i;
                llama_batch_ext_set_pos(batch, idx, &at);
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                std::fprintf(stderr, "case %zu: decode failed at %d\n", ci, pos);
                return 1;
            }
            const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
            for (int i = 0; i < take; ++i) {
                const float * logits = llama_get_logits_ith(ctx, i);
                if (!logits) {
                    std::fprintf(stderr, "case %zu: no logits at %d\n", ci, pos + i);
                    return 1;
                }
                int best = 0;
                float top = logits[0];
                for (int t = 1; t < nv; ++t) {
                    if (logits[t] > top) {
                        top = logits[t];
                        best = t;
                    }
                }
                if (best != want[static_cast<size_t>(pos + i)]) bad += 1;
            }
        }
        llama_batch_ext_free(batch);
        std::printf("case %zu: %d/%d wrong\n", ci, bad, n);
        if (bad == 0) passed += 1;
    }
    std::printf("passed %d/%zu\n", passed, cases.size());
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return passed == static_cast<int>(cases.size()) ? 0 : 1;
}
