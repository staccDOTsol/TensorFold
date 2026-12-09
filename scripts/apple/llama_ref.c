// llama.cpp reference for the Apple backends: teacher-forced logits and greedy decode of one prompt.
// usage: llama_ref MODEL PROMPT_FILE OUT_PREFIX N_GEN [N_GPU_LAYERS]
// writes OUT_PREFIX.tokens (int32), OUT_PREFIX.logits (float32 n x vocab), OUT_PREFIX.gen (int32); prints JSON.
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int argmax(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }
static void quiet(enum ggml_log_level level, const char *text, void *user) { (void)level; (void)text; (void)user; }

int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s MODEL PROMPT_FILE OUT_PREFIX N_GEN [NGL]\n", argv[0]); return 2; }
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = argc > 5 ? atoi(argv[5]) : 999;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    FILE *f = fopen(argv[2], "rb"); fseek(f, 0, SEEK_END); long len = ftell(f); fseek(f, 0, SEEK_SET);
    char *text = malloc(len + 1); fread(text, 1, len, f); text[len] = 0; fclose(f);
    int n = -llama_tokenize(vocab, text, (int)len, NULL, 0, true, true);
    llama_token *tok = malloc(sizeof(llama_token) * n);
    llama_tokenize(vocab, text, (int)len, tok, n, true, true);
    int ngen = atoi(argv[4]);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + ngen + 16; cp.n_batch = cp.n_ctx; cp.n_ubatch = cp.n_ctx;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    int nv = llama_vocab_n_tokens(vocab);
    struct llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) { b.token[i] = tok[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
    b.n_tokens = n;
    double t0 = now();
    if (llama_decode(ctx, b)) { fprintf(stderr, "prefill failed\n"); return 1; }
    float *last = llama_get_logits_ith(ctx, n - 1);
    double t1 = now();
    char path[4096];
    snprintf(path, sizeof path, "%s.tokens", argv[3]); f = fopen(path, "wb"); fwrite(tok, sizeof(llama_token), n, f); fclose(f);
    snprintf(path, sizeof path, "%s.logits", argv[3]); f = fopen(path, "wb");
    for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), nv, f);
    fclose(f);
    llama_token *gen = malloc(sizeof(llama_token) * (ngen > 0 ? ngen : 1));
    gen[0] = argmax(last, nv);
    struct llama_batch one = llama_batch_init(1, 0, 1);
    double t2 = now();
    for (int g = 1; g < ngen; g++) {
        one.token[0] = gen[g - 1]; one.pos[0] = n + g - 1; one.n_seq_id[0] = 1; one.seq_id[0][0] = 0; one.logits[0] = 1; one.n_tokens = 1;
        if (llama_decode(ctx, one)) { fprintf(stderr, "decode failed\n"); return 1; }
        gen[g] = argmax(llama_get_logits_ith(ctx, 0), nv);
    }
    double t3 = now();
    snprintf(path, sizeof path, "%s.gen", argv[3]); f = fopen(path, "wb"); fwrite(gen, sizeof(llama_token), ngen, f); fclose(f);
    printf("{\"n_prompt\": %d, \"n_vocab\": %d, \"prefill_seconds\": %.4f, \"prefill_tps\": %.2f, \"decode_tokens\": %d, \"decode_seconds\": %.4f, \"decode_tps\": %.2f}\n",
           n, nv, t1 - t0, n / (t1 - t0), ngen - 1, t3 - t2, (ngen - 1) / (t3 - t2));
    llama_batch_free(b); llama_batch_free(one); llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
