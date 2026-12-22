#ifndef WAR_ENGINE_H
#define WAR_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WAR_MAGIC   0x38524157u  /* "WAR8" em little-endian */
#define WAR_VERSION 1u
#define WAR_QK      32           /* Bloco Q8_0: 32 pesos int8 + 1 escala float */

/* Cabecalho fixo de 64 bytes no inicio do arquivo .war */
typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t  d_model;
    int32_t  n_heads;
    int32_t  n_blocks;
    int32_t  hidden_dim;
    int32_t  vocab_size;
    int32_t  context_length;
    int32_t  group_size;     /* WAR_QK = 32 */
    int32_t  step;
    float    val_loss;
    float    rope_base;
    float    rms_eps;
    uint32_t reserved[3];
} WarHeader;

/* Matriz quantizada Q8_0 (weight-only, layout SoA alinhado para AVX2):
   W_real[r, c] ~= scales[r * (cols/32) + c/32] * qs[r * cols + c] */
typedef struct {
    int rows;
    int cols;
    const float  *scales;    /* [rows * (cols / 32)] */
    const int8_t *qs;        /* [rows * cols] */
} WarQ8Matrix;

/* Pesos de 1 bloco Transformer apontando direto para o mmap */
typedef struct {
    const float *ln1_w;      /* [d_model] */
    WarQ8Matrix  q_w;        /* [d_model, d_model] */
    const float *q_b;        /* [d_model] */
    WarQ8Matrix  k_w;        /* [d_model, d_model] */
    const float *k_b;        /* [d_model] */
    WarQ8Matrix  v_w;        /* [d_model, d_model] */
    const float *v_b;        /* [d_model] */
    WarQ8Matrix  out_w;      /* [d_model, d_model] */
    const float *out_b;      /* [d_model] */

    const float *ln2_w;      /* [d_model] */
    WarQ8Matrix  w1;         /* [hidden_dim, d_model] */
    WarQ8Matrix  w2;         /* [d_model, hidden_dim] */
    WarQ8Matrix  w3;         /* [hidden_dim, d_model] */
} WarBlockWeights;

typedef struct WarModel WarModel;

/* Carrega modelo via mmap (boot instantaneo) e aloca KV-Cache + scratchpads */
WarModel *war_load(const char *bin_path, int max_ctx_len, int num_threads);
void      war_free(WarModel *m);

/* Metadados do modelo carregado */
WarHeader war_get_header(const WarModel *m);
void      war_set_threads(WarModel *m, int num_threads);

/* Zera a posicao atual do KV-Cache */
void      war_reset_cache(WarModel *m);

/* Avanca 1 token na posicao `pos` (atualiza KV-Cache).
   Se `compute_logits != 0`, calcula os logits [vocab_size] e retorna ponteiro.
   Durante prefill dos tokens intermediarios, passe `compute_logits = 0` para pular o LM Head! */
const float *war_forward_token(WarModel *m, int token_id, int pos, int compute_logits);

/* Prefill de uma sequencia completa de tokens a partir de `start_pos` (com batch AVX2!).
   Retorna os logits do ultimo token. */
const float *war_prefill(WarModel *m, const int *tokens, int n_tokens, int start_pos);

/* Avanca um lote de `n_tokens` a partir de `start_pos` (atualiza KV-Cache causalmente)
   usando o micro-kernel AVX2 Q8_0 batch-8 (ate 8x menos banda de RAM!).
   Calcula logits apenas para t >= logits_from (se logits_from < 0 ou >= n_tokens, pula LM Head).
   Se out_logits != NULL, grava [(n_tokens - logits_from) * vocab_size] floats.
   Retorna 0 em sucesso, -1 em erro. */
int war_forward_batch(WarModel *m,
                      const int *tokens,
                      int n_tokens,
                      int start_pos,
                      int logits_from,
                      float *out_logits);

/* Avalia NLL exata (sum(-log P(targets[i]))) e exact_match (1 se todos argmax==target)
   para posicoes t em [score_from, n_tokens - 1], 100% em C puro (zero copia de logits!). */
int war_eval_nll(WarModel *m,
                 const int *tokens,
                 int n_tokens,
                 int start_pos,
                 int score_from,
                 const int *targets,
                 double *out_nll_sum,
                 int *out_exact_match);

/* Amostragem em C puro: Temp + Min-P + Top-K + Top-P + RepPenalty */
int war_sample(WarModel *m,
               const float *logits,
               const int *recent_tokens, int n_recent,
               float temperature,
               int top_k,
               float top_p,
               float min_p,
               float rep_penalty,
               uint64_t *rng_state);

double war_time_now(void);

#ifdef __cplusplus
}
#endif

#endif /* WAR_ENGINE_H */
