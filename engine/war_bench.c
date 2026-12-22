#include "war_engine.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1] : "war_q8.bin";
    int n_tokens     = (argc > 2) ? atoi(argv[2]) : 80;
    int threads      = (argc > 3) ? atoi(argv[3]) : 6;

    double t0 = war_time_now();
    WarModel *m = war_load(path, 2048, threads);
    double t_load = war_time_now() - t0;
    if (!m) return 1;

    WarHeader h = war_get_header(m);
    printf("W.A.R. C Engine (Q8_0 + AVX2+FMA + OpenMP + mmap)\n");
    printf("   Step: %d | Val Loss: %.4f | %d blocos | d=%d | vocab=%d | threads=%d\n",
           h.step, h.val_loss, h.n_blocks, h.d_model, h.vocab_size, threads);
    printf("   Tempo de boot (mmap): %.4f s\n", t_load);

    /* Warmup curto */
    const float *logits = war_forward_token(m, 785, 0, 1);
    if (!logits) { war_free(m); return 1; }

    /* Benchmark puro de decode (T=1, greedy) */
    int tok = 785; /* "The" no Qwen */
    uint64_t rng = 42;
    t0 = war_time_now();
    for (int i = 0; i < n_tokens; i++) {
        logits = war_forward_token(m, tok, i, 1);
        tok = war_sample(m, logits, NULL, 0, 0.0f, 0, 1.0f, 0.0f, 1.0f, &rng);
    }
    double t_dec = war_time_now() - t0;
    printf("   Decode (%d tokens): %.3f s -> %.2f tok/s (%.2f ms/tok)\n",
           n_tokens, t_dec, (double)n_tokens / t_dec, (t_dec / n_tokens) * 1000.0);

    war_free(m);
    return 0;
}
