#define _POSIX_C_SOURCE 200809L
#include "war_engine.h"

#include <fcntl.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* =========================================================================
 * 1. UTILITARIOS: TEMPO, MEMORIA ALINHADA (64B) E ALINHAMENTO DO MMAP
 * ========================================================================= */

double war_time_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float *alloc_f32(size_t count) {
    size_t bytes = count * sizeof(float);
    size_t aligned = ((bytes + 63u) / 64u) * 64u;
    if (aligned == 0) aligned = 64u;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, aligned) != 0) return NULL;
    memset(ptr, 0, aligned);
    return (float *)ptr;
}

static inline size_t align64(size_t off) {
    return (off + 63u) & ~(size_t)63u;
}

static inline const float *consume_f32(const uint8_t *base, size_t *off, size_t file_size, size_t n) {
    *off = align64(*off);
    size_t bytes = n * sizeof(float);
    if (*off + bytes > file_size) return NULL;
    const float *p = (const float *)(base + *off);
    *off += bytes;
    return p;
}

static int consume_q8(const uint8_t *base, size_t *off, size_t file_size,
                      int rows, int cols, WarQ8Matrix *out) {
    if (cols % WAR_QK != 0) return -1;
    size_t n_scales = (size_t)rows * (size_t)(cols / WAR_QK);
    size_t n_qs     = (size_t)rows * (size_t)cols;

    *off = align64(*off);
    if (*off + n_scales * sizeof(float) > file_size) return -1;
    out->scales = (const float *)(base + *off);
    *off += n_scales * sizeof(float);

    *off = align64(*off);
    if (*off + n_qs * sizeof(int8_t) > file_size) return -1;
    out->qs = (const int8_t *)(base + *off);
    *off += n_qs * sizeof(int8_t);

    out->rows = rows;
    out->cols = cols;
    return 0;
}

/* =========================================================================
 * 2. ESTRUTURA INTERNA DO MODELO (ZERO GRADIENTES, ZERO MALLOC NO DECODE)
 * ========================================================================= */

struct WarModel {
    WarHeader hdr;
    int max_ctx;
    int d_head;
    int num_threads;

    /* Mapeamento mmap direto do arquivo war_q8.bin */
    int      fd;
    void    *mmap_ptr;
    size_t   mmap_size;

    /* Pesos (apontam direto para o mmap) */
    WarQ8Matrix      token_emb;   /* [vocab_size, d_model] (tambem usado como lm_head!) */
    WarBlockWeights *blocks;      /* [n_blocks] */
    const float     *ln_f_w;      /* [d_model] */

    /* Tabelas RoPE pre-computadas [max_ctx * (d_head / 2)] */
    float *rope_cos;
    float *rope_sin;

    /* KV-Cache layout [n_blocks][n_heads][max_ctx][d_head] (contiguo por cabeca!) */
    float *k_cache;
    float *v_cache;

    /* Scratchpads de ativacao (100% FP32 alinhados em 64B) */
    float *x;          /* [d_model] */
    float *xb;         /* [d_model] */
    float *q;          /* [d_model] */
    float *k;          /* [d_model] */
    float *v;          /* [d_model] */
    float *attn_out;   /* [d_model] */
    float *att_scores; /* [n_heads * max_ctx] */
    float *h1;         /* [hidden_dim] */
    float *h3;         /* [hidden_dim] */
    float *logits;     /* [vocab_size] */

    /* Scratchpads de lote (batch prefill/eval, chunk=64 tokens -> ~4.5 MB) */
    int    chunk_cap;
    float *bx;         /* [chunk_cap * d_model] */
    float *bxb;        /* [chunk_cap * d_model] */
    float *bq;         /* [chunk_cap * d_model] */
    float *bk;         /* [chunk_cap * d_model] */
    float *bv;         /* [chunk_cap * d_model] */
    float *batt_out;   /* [chunk_cap * d_model] */
    float *bh1;        /* [chunk_cap * hidden_dim] */
    float *bh3;        /* [chunk_cap * hidden_dim] */
    float *blogits;    /* [8 * vocab_size] (~4.8 MB para LM Head batch-8) */

    /* Scratchpads de amostragem */
    float *sample_buf; /* [vocab_size] */
    int   *sample_idx; /* [vocab_size] */
};

/* =========================================================================
 * 3. KERNELS AVX2 + FMA (CALIBRADOS PARA RYZEN 5 5600GT / ZEN 3)
 * ========================================================================= */

#if defined(__AVX2__) && defined(__FMA__)
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#endif

static void rmsnorm_f32(float * restrict out,
                        const float * restrict x,
                        const float * restrict w,
                        int n, float eps) {
    float ss = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vss = _mm256_setzero_ps();
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    ss = hsum256_ps(vss);
    for (; i < n; i++) ss += x[i] * x[i];
#else
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
#endif
    float inv = 1.0f / sqrtf(ss / (float)n + eps);

#if defined(__AVX2__) && defined(__FMA__)
    __m256 vinv = _mm256_set1_ps(inv);
    int j = 0;
    for (; j <= n - 8; j += 8) {
        __m256 vx = _mm256_loadu_ps(x + j);
        __m256 vw = _mm256_loadu_ps(w + j);
        _mm256_storeu_ps(out + j, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
    for (; j < n; j++) out[j] = x[j] * inv * w[j];
#else
    for (int j = 0; j < n; j++) out[j] = x[j] * inv * w[j];
#endif
}

/* Kernel Q8_0 x FP32 (weight-only bloco 32, ativacoes 100% FP32!).
   Processa 2 linhas de W por vez para reusar os loads de x nos registradores YMM. */
static void q8_matvec(float * restrict y,
                      const WarQ8Matrix *W,
                      const float * restrict x,
                      const float * restrict bias,
                      int num_threads) {
    const int rows = W->rows;
    const int cols = W->cols;
    const int n_blocks = cols / WAR_QK;
    const float  * restrict all_s = W->scales;
    const int8_t * restrict all_q = W->qs;
    const int pairs = rows / 2;

    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int p = 0; p < pairs; p++) {
        int r0 = p * 2;
        int r1 = r0 + 1;
        const float  * restrict s0 = all_s + (size_t)r0 * n_blocks;
        const float  * restrict s1 = all_s + (size_t)r1 * n_blocks;
        const int8_t * restrict q0 = all_q + (size_t)r0 * cols;
        const int8_t * restrict q1 = all_q + (size_t)r1 * cols;

#if defined(__AVX2__) && defined(__FMA__)
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();

        for (int b = 0; b < n_blocks; b++) {
            const float * restrict xb = x + b * 32;
            __m256 vx0 = _mm256_loadu_ps(xb);
            __m256 vx1 = _mm256_loadu_ps(xb + 8);
            __m256 vx2 = _mm256_loadu_ps(xb + 16);
            __m256 vx3 = _mm256_loadu_ps(xb + 24);

            /* Linha r0: 32 int8 -> 4 vetores fp32 -> dot com x -> escala s0[b] */
            const int8_t *qb0 = q0 + b * 32;
            __m256 w00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb0))));
            __m256 w01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb0 + 8))));
            __m256 w02 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb0 + 16))));
            __m256 w03 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb0 + 24))));
            __m256 p0a = _mm256_mul_ps(w00, vx0);
            __m256 p0b = _mm256_mul_ps(w01, vx1);
            p0a = _mm256_fmadd_ps(w02, vx2, p0a);
            p0b = _mm256_fmadd_ps(w03, vx3, p0b);
            acc0 = _mm256_fmadd_ps(_mm256_add_ps(p0a, p0b), _mm256_set1_ps(s0[b]), acc0);

            /* Linha r1: reutiliza vx0..vx3 ja nos registradores! */
            const int8_t *qb1 = q1 + b * 32;
            __m256 w10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb1))));
            __m256 w11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb1 + 8))));
            __m256 w12 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb1 + 16))));
            __m256 w13 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb1 + 24))));
            __m256 p1a = _mm256_mul_ps(w10, vx0);
            __m256 p1b = _mm256_mul_ps(w11, vx1);
            p1a = _mm256_fmadd_ps(w12, vx2, p1a);
            p1b = _mm256_fmadd_ps(w13, vx3, p1b);
            acc1 = _mm256_fmadd_ps(_mm256_add_ps(p1a, p1b), _mm256_set1_ps(s1[b]), acc1);
        }

        float sum0 = hsum256_ps(acc0);
        float sum1 = hsum256_ps(acc1);
#else
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            float d0 = s0[b], d1 = s1[b];
            float b0 = 0.0f, b1 = 0.0f;
            const float *xb = x + b * 32;
            const int8_t *qb0 = q0 + b * 32;
            const int8_t *qb1 = q1 + b * 32;
            for (int k = 0; k < 32; k++) {
                b0 += (float)qb0[k] * xb[k];
                b1 += (float)qb1[k] * xb[k];
            }
            sum0 += b0 * d0;
            sum1 += b1 * d1;
        }
#endif
        y[r0] = bias ? (sum0 + bias[r0]) : sum0;
        y[r1] = bias ? (sum1 + bias[r1]) : sum1;
    }

    /* Caso rows seja impar (ex.: vocab_size = 151665!) */
    if (rows & 1) {
        int r = rows - 1;
        const float  *s = all_s + (size_t)r * n_blocks;
        const int8_t *q = all_q + (size_t)r * cols;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            float bs = 0.0f;
            for (int k = 0; k < 32; k++) bs += (float)q[b * 32 + k] * x[b * 32 + k];
            sum += bs * s[b];
        }
        y[r] = bias ? (sum + bias[r]) : sum;
    }
}

/* Micro-kernel Q8_0 x FP32 em LOTE (Y[T, rows] = X[T, cols] @ W^T + bias):
   Le cada peso Q8_0 da RAM 1 UNICA VEZ para 8 tokens simultaneos (8x menos banda DDR4!)
   com 8 acumuladores YMM (zero register spill nos 16 YMMs do Zen 3!). */
static void q8_matmul_batch(float * restrict Y,
                            const WarQ8Matrix *W,
                            const float * restrict X,
                            const float * restrict bias,
                            int T,
                            int num_threads) {
    if (T == 1) {
        q8_matvec(Y, W, X, bias, num_threads);
        return;
    }

    const int rows = W->rows;
    const int cols = W->cols;
    const int n_blocks = cols / WAR_QK;
    const float  * restrict all_s = W->scales;
    const int8_t * restrict all_q = W->qs;

    for (int t0 = 0; t0 < T; ) {
        int rem = T - t0;
        if (rem >= 8) {
            const float *x0 = X + (size_t)(t0 + 0) * cols;
            const float *x1 = X + (size_t)(t0 + 1) * cols;
            const float *x2 = X + (size_t)(t0 + 2) * cols;
            const float *x3 = X + (size_t)(t0 + 3) * cols;
            const float *x4 = X + (size_t)(t0 + 4) * cols;
            const float *x5 = X + (size_t)(t0 + 5) * cols;
            const float *x6 = X + (size_t)(t0 + 6) * cols;
            const float *x7 = X + (size_t)(t0 + 7) * cols;
            float *y0 = Y + (size_t)(t0 + 0) * rows;
            float *y1 = Y + (size_t)(t0 + 1) * rows;
            float *y2 = Y + (size_t)(t0 + 2) * rows;
            float *y3 = Y + (size_t)(t0 + 3) * rows;
            float *y4 = Y + (size_t)(t0 + 4) * rows;
            float *y5 = Y + (size_t)(t0 + 5) * rows;
            float *y6 = Y + (size_t)(t0 + 6) * rows;
            float *y7 = Y + (size_t)(t0 + 7) * rows;

            #pragma omp parallel for schedule(static) num_threads(num_threads)
            for (int r = 0; r < rows; r++) {
                const float  * restrict sr = all_s + (size_t)r * n_blocks;
                const int8_t * restrict qr = all_q + (size_t)r * cols;
                float bval = bias ? bias[r] : 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                __m256 a4 = _mm256_setzero_ps();
                __m256 a5 = _mm256_setzero_ps();
                __m256 a6 = _mm256_setzero_ps();
                __m256 a7 = _mm256_setzero_ps();

                for (int b = 0; b < n_blocks; b++) {
                    __m256 vs = _mm256_set1_ps(sr[b]);
                    const int8_t *qb = qr + b * 32;
                    int base = b * 32;
                    for (int g = 0; g < 32; g += 8) {
                        __m256 vw = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb + g)))),
                            vs
                        );
                        int off = base + g;
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + off), a0);
                        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + off), a1);
                        a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + off), a2);
                        a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + off), a3);
                        a4 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x4 + off), a4);
                        a5 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x5 + off), a5);
                        a6 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x6 + off), a6);
                        a7 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x7 + off), a7);
                    }
                }
                y0[r] = hsum256_ps(a0) + bval;
                y1[r] = hsum256_ps(a1) + bval;
                y2[r] = hsum256_ps(a2) + bval;
                y3[r] = hsum256_ps(a3) + bval;
                y4[r] = hsum256_ps(a4) + bval;
                y5[r] = hsum256_ps(a5) + bval;
                y6[r] = hsum256_ps(a6) + bval;
                y7[r] = hsum256_ps(a7) + bval;
#else
                float s[8] = {0};
                for (int b = 0; b < n_blocks; b++) {
                    float sc = sr[b];
                    for (int k = 0; k < 32; k++) {
                        float wv = (float)qr[b * 32 + k] * sc;
                        int off = b * 32 + k;
                        s[0] += wv * x0[off]; s[1] += wv * x1[off];
                        s[2] += wv * x2[off]; s[3] += wv * x3[off];
                        s[4] += wv * x4[off]; s[5] += wv * x5[off];
                        s[6] += wv * x6[off]; s[7] += wv * x7[off];
                    }
                }
                y0[r] = s[0] + bval; y1[r] = s[1] + bval; y2[r] = s[2] + bval; y3[r] = s[3] + bval;
                y4[r] = s[4] + bval; y5[r] = s[5] + bval; y6[r] = s[6] + bval; y7[r] = s[7] + bval;
#endif
            }
            t0 += 8;
        } else if (rem >= 4) {
            const float *x0 = X + (size_t)(t0 + 0) * cols;
            const float *x1 = X + (size_t)(t0 + 1) * cols;
            const float *x2 = X + (size_t)(t0 + 2) * cols;
            const float *x3 = X + (size_t)(t0 + 3) * cols;
            float *y0 = Y + (size_t)(t0 + 0) * rows;
            float *y1 = Y + (size_t)(t0 + 1) * rows;
            float *y2 = Y + (size_t)(t0 + 2) * rows;
            float *y3 = Y + (size_t)(t0 + 3) * rows;

            #pragma omp parallel for schedule(static) num_threads(num_threads)
            for (int r = 0; r < rows; r++) {
                const float  * restrict sr = all_s + (size_t)r * n_blocks;
                const int8_t * restrict qr = all_q + (size_t)r * cols;
                float bval = bias ? bias[r] : 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                for (int b = 0; b < n_blocks; b++) {
                    __m256 vs = _mm256_set1_ps(sr[b]);
                    const int8_t *qb = qr + b * 32;
                    int base = b * 32;
                    for (int g = 0; g < 32; g += 8) {
                        __m256 vw = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb + g)))),
                            vs
                        );
                        int off = base + g;
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + off), a0);
                        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + off), a1);
                        a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + off), a2);
                        a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + off), a3);
                    }
                }
                y0[r] = hsum256_ps(a0) + bval;
                y1[r] = hsum256_ps(a1) + bval;
                y2[r] = hsum256_ps(a2) + bval;
                y3[r] = hsum256_ps(a3) + bval;
#else
                float s[4] = {0};
                for (int b = 0; b < n_blocks; b++) {
                    float sc = sr[b];
                    for (int k = 0; k < 32; k++) {
                        float wv = (float)qr[b * 32 + k] * sc;
                        int off = b * 32 + k;
                        s[0] += wv * x0[off]; s[1] += wv * x1[off];
                        s[2] += wv * x2[off]; s[3] += wv * x3[off];
                    }
                }
                y0[r] = s[0] + bval; y1[r] = s[1] + bval; y2[r] = s[2] + bval; y3[r] = s[3] + bval;
#endif
            }
            t0 += 4;
        } else {
            /* Resto de 1..3 tokens: processa junto num unico loop (zero releitura de W) */
            const float *xs[3];
            float *ys[3];
            for (int j = 0; j < rem; j++) {
                xs[j] = X + (size_t)(t0 + j) * cols;
                ys[j] = Y + (size_t)(t0 + j) * rows;
            }
            if (rem == 1) {
                q8_matvec(ys[0], W, xs[0], bias, num_threads);
            } else {
                #pragma omp parallel for schedule(static) num_threads(num_threads)
                for (int r = 0; r < rows; r++) {
                    const float  * restrict sr = all_s + (size_t)r * n_blocks;
                    const int8_t * restrict qr = all_q + (size_t)r * cols;
                    float bval = bias ? bias[r] : 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
                    __m256 a0 = _mm256_setzero_ps();
                    __m256 a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps();
                    for (int b = 0; b < n_blocks; b++) {
                        __m256 vs = _mm256_set1_ps(sr[b]);
                        const int8_t *qb = qr + b * 32;
                        int base = b * 32;
                        for (int g = 0; g < 32; g += 8) {
                            __m256 vw = _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qb + g)))),
                                vs
                            );
                            int off = base + g;
                            a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(xs[0] + off), a0);
                            a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(xs[1] + off), a1);
                            if (rem == 3) a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(xs[2] + off), a2);
                        }
                    }
                    ys[0][r] = hsum256_ps(a0) + bval;
                    ys[1][r] = hsum256_ps(a1) + bval;
                    if (rem == 3) ys[2][r] = hsum256_ps(a2) + bval;
#else
                    float s0 = 0, s1 = 0, s2 = 0;
                    for (int b = 0; b < n_blocks; b++) {
                        float sc = sr[b];
                        for (int k = 0; k < 32; k++) {
                            float wv = (float)qr[b * 32 + k] * sc;
                            int off = b * 32 + k;
                            s0 += wv * xs[0][off];
                            s1 += wv * xs[1][off];
                            if (rem == 3) s2 += wv * xs[2][off];
                        }
                    }
                    ys[0][r] = s0 + bval;
                    ys[1][r] = s1 + bval;
                    if (rem == 3) ys[2][r] = s2 + bval;
#endif
                }
            }
            t0 += rem;
        }
    }
}

/* Desquantiza 1 linha da tabela de embeddings Q8_0 (0 memoria extra para emb FP32) */
static void q8_embedding_lookup(float * restrict out, const WarQ8Matrix *emb, int token_id) {
    const int cols = emb->cols;
    const int n_blocks = cols / WAR_QK;
    const float  *s = emb->scales + (size_t)token_id * n_blocks;
    const int8_t *q = emb->qs     + (size_t)token_id * cols;

    for (int b = 0; b < n_blocks; b++) {
        float scale = s[b];
        const int8_t *qb = q + b * 32;
        float *ob = out + b * 32;
        for (int k = 0; k < 32; k++) {
            ob[k] = (float)qb[k] * scale;
        }
    }
}

static inline float dot_f32(const float * restrict a, const float * restrict b, int n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 v = _mm256_setzero_ps();
    int i = 0;
    for (; i <= n - 8; i += 8) {
        v = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v);
    }
    float s = hsum256_ps(v);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

static inline void axpy_f32(float * restrict y, const float * restrict x, float a, int n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i <= n - 8; i += 8) {
        __m256 vy = _mm256_loadu_ps(y + i);
        __m256 vx = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, vx, vy));
    }
    for (; i < n; i++) y[i] += a * x[i];
#else
    for (int i = 0; i < n; i++) y[i] += a * x[i];
#endif
}

/* RoPE split-half IDENTICO ao W.A.R-tests.py:
   q[i]      = q[i] * cos - q[i + half] * sin
   q[i+half] = q[i + half] * cos + q[i] * sin */
static void apply_rope_split_half(float *q, float *k,
                                  int n_heads, int d_head,
                                  const float *cos_p, const float *sin_p) {
    int half = d_head / 2;
    for (int h = 0; h < n_heads; h++) {
        float *qh = q + h * d_head;
        float *kh = k + h * d_head;
        for (int i = 0; i < half; i++) {
            float c = cos_p[i];
            float s = sin_p[i];

            float q0 = qh[i];
            float q1 = qh[i + half];
            qh[i]        = q0 * c - q1 * s;
            qh[i + half] = q1 * c + q0 * s;

            float k0 = kh[i];
            float k1 = kh[i + half];
            kh[i]        = k0 * c - k1 * s;
            kh[i + half] = k1 * c + k0 * s;
        }
    }
}

/* =========================================================================
 * 4. CARREGAMENTO (MMAP) E LIBERACAO
 * ========================================================================= */

WarModel *war_load(const char *bin_path, int max_ctx_len, int num_threads) {
    int fd = open(bin_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[war_engine] Erro ao abrir %s\n", bin_path);
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(WarHeader)) {
        fprintf(stderr, "[war_engine] Arquivo invalido ou vazio: %s\n", bin_path);
        close(fd);
        return NULL;
    }

    size_t file_size = (size_t)st.st_size;
    void *ptr = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        fprintf(stderr, "[war_engine] Falha no mmap de %s\n", bin_path);
        close(fd);
        return NULL;
    }

    WarModel *m = (WarModel *)calloc(1, sizeof(WarModel));
    if (!m) {
        munmap(ptr, file_size);
        close(fd);
        return NULL;
    }

    m->fd        = fd;
    m->mmap_ptr  = ptr;
    m->mmap_size = file_size;
    memcpy(&m->hdr, ptr, sizeof(WarHeader));

    if (m->hdr.magic != WAR_MAGIC || m->hdr.version != WAR_VERSION || m->hdr.group_size != WAR_QK) {
        fprintf(stderr, "[war_engine] Header invalido (magic=0x%x, ver=%u, qk=%d)\n",
                m->hdr.magic, m->hdr.version, m->hdr.group_size);
        war_free(m);
        return NULL;
    }

    int D = m->hdr.d_model;
    int H = m->hdr.n_heads;
    int L = m->hdr.n_blocks;
    int F = m->hdr.hidden_dim;
    int V = m->hdr.vocab_size;

    m->d_head      = D / H;
    m->max_ctx     = (max_ctx_len > 0 && max_ctx_len <= m->hdr.context_length)
                         ? max_ctx_len
                         : m->hdr.context_length;
    m->num_threads = (num_threads > 0) ? num_threads : 6;
    omp_set_num_threads(m->num_threads);

    /* Mapeia ponteiros dos pesos direto no arquivo mmap */
    const uint8_t *base = (const uint8_t *)ptr;
    size_t off = sizeof(WarHeader);

    if (consume_q8(base, &off, file_size, V, D, &m->token_emb) != 0) goto fail;

    m->blocks = (WarBlockWeights *)calloc((size_t)L, sizeof(WarBlockWeights));
    if (!m->blocks) goto fail;

    for (int l = 0; l < L; l++) {
        WarBlockWeights *b = &m->blocks[l];
        b->ln1_w = consume_f32(base, &off, file_size, (size_t)D);
        if (!b->ln1_w) goto fail;
        if (consume_q8(base, &off, file_size, D, D, &b->q_w) != 0) goto fail;
        b->q_b = consume_f32(base, &off, file_size, (size_t)D);
        if (!b->q_b) goto fail;
        if (consume_q8(base, &off, file_size, D, D, &b->k_w) != 0) goto fail;
        b->k_b = consume_f32(base, &off, file_size, (size_t)D);
        if (!b->k_b) goto fail;
        if (consume_q8(base, &off, file_size, D, D, &b->v_w) != 0) goto fail;
        b->v_b = consume_f32(base, &off, file_size, (size_t)D);
        if (!b->v_b) goto fail;
        if (consume_q8(base, &off, file_size, D, D, &b->out_w) != 0) goto fail;
        b->out_b = consume_f32(base, &off, file_size, (size_t)D);
        if (!b->out_b) goto fail;

        b->ln2_w = consume_f32(base, &off, file_size, (size_t)D);
        if (!b->ln2_w) goto fail;
        if (consume_q8(base, &off, file_size, F, D, &b->w1) != 0) goto fail;
        if (consume_q8(base, &off, file_size, D, F, &b->w2) != 0) goto fail;
        if (consume_q8(base, &off, file_size, F, D, &b->w3) != 0) goto fail;
    }

    m->ln_f_w = consume_f32(base, &off, file_size, (size_t)D);
    if (!m->ln_f_w) goto fail;

    /* Pre-computa tabelas RoPE [max_ctx, d_head / 2] */
    int half = m->d_head / 2;
    m->rope_cos = alloc_f32((size_t)m->max_ctx * (size_t)half);
    m->rope_sin = alloc_f32((size_t)m->max_ctx * (size_t)half);
    if (!m->rope_cos || !m->rope_sin) goto fail;

    for (int pos = 0; pos < m->max_ctx; pos++) {
        for (int i = 0; i < half; i++) {
            double inv_freq = 1.0 / pow((double)m->hdr.rope_base, (double)(2 * i) / (double)m->d_head);
            double angle = (double)pos * inv_freq;
            m->rope_cos[(size_t)pos * half + i] = (float)cos(angle);
            m->rope_sin[(size_t)pos * half + i] = (float)sin(angle);
        }
    }

    /* KV-Cache e buffers de ativacao */
    size_t kv_elems = (size_t)L * (size_t)H * (size_t)m->max_ctx * (size_t)m->d_head;
    m->chunk_cap  = 64;
    m->k_cache    = alloc_f32(kv_elems);
    m->v_cache    = alloc_f32(kv_elems);
    m->x          = alloc_f32((size_t)D);
    m->xb         = alloc_f32((size_t)D);
    m->q          = alloc_f32((size_t)D);
    m->k          = alloc_f32((size_t)D);
    m->v          = alloc_f32((size_t)D);
    m->attn_out   = alloc_f32((size_t)D);
    m->att_scores = alloc_f32((size_t)m->chunk_cap * (size_t)H * (size_t)m->max_ctx);
    m->h1         = alloc_f32((size_t)F);
    m->h3         = alloc_f32((size_t)F);
    m->logits     = alloc_f32((size_t)V);
    m->bx         = alloc_f32((size_t)m->chunk_cap * (size_t)D);
    m->bxb        = alloc_f32((size_t)m->chunk_cap * (size_t)D);
    m->bq         = alloc_f32((size_t)m->chunk_cap * (size_t)D);
    m->bk         = alloc_f32((size_t)m->chunk_cap * (size_t)D);
    m->bv         = alloc_f32((size_t)m->chunk_cap * (size_t)D);
    m->batt_out   = alloc_f32((size_t)m->chunk_cap * (size_t)D);
    m->bh1        = alloc_f32((size_t)m->chunk_cap * (size_t)F);
    m->bh3        = alloc_f32((size_t)m->chunk_cap * (size_t)F);
    m->blogits    = alloc_f32((size_t)8 * (size_t)V);
    m->sample_buf = alloc_f32((size_t)V);
    m->sample_idx = (int *)malloc((size_t)V * sizeof(int));

    if (!m->k_cache || !m->v_cache || !m->x || !m->xb || !m->q || !m->k || !m->v ||
        !m->attn_out || !m->att_scores || !m->h1 || !m->h3 || !m->logits ||
        !m->bx || !m->bxb || !m->bq || !m->bk || !m->bv || !m->batt_out ||
        !m->bh1 || !m->bh3 || !m->blogits || !m->sample_buf || !m->sample_idx) {
        goto fail;
    }

    return m;

fail:
    fprintf(stderr, "[war_engine] Erro ao mapear tensores ou alocar memoria.\n");
    war_free(m);
    return NULL;
}

void war_free(WarModel *m) {
    if (!m) return;
    free(m->blocks);
    free(m->rope_cos);
    free(m->rope_sin);
    free(m->k_cache);
    free(m->v_cache);
    free(m->x);
    free(m->xb);
    free(m->q);
    free(m->k);
    free(m->v);
    free(m->attn_out);
    free(m->att_scores);
    free(m->h1);
    free(m->h3);
    free(m->logits);
    free(m->bx);
    free(m->bxb);
    free(m->bq);
    free(m->bk);
    free(m->bv);
    free(m->batt_out);
    free(m->bh1);
    free(m->bh3);
    free(m->blogits);
    free(m->sample_buf);
    free(m->sample_idx);
    if (m->mmap_ptr && m->mmap_ptr != MAP_FAILED) {
        munmap(m->mmap_ptr, m->mmap_size);
    }
    if (m->fd >= 0) close(m->fd);
    free(m);
}

WarHeader war_get_header(const WarModel *m) {
    return m->hdr;
}

void war_set_threads(WarModel *m, int num_threads) {
    if (!m || num_threads <= 0) return;
    m->num_threads = num_threads;
    omp_set_num_threads(num_threads);
}

void war_reset_cache(WarModel *m) {
    (void)m; /* KV-Cache e sobrescrito conforme pos avanca */
}

/* =========================================================================
 * 5. FORWARD PASS DO TRANSFORMER (W.A.R. EXATO COM KV-CACHE O(1))
 * ========================================================================= */

const float *war_forward_token(WarModel *m, int token_id, int pos, int compute_logits) {
    if (!m || token_id < 0 || token_id >= m->hdr.vocab_size || pos < 0 || pos >= m->max_ctx) {
        return NULL;
    }

    const int D      = m->hdr.d_model;
    const int H      = m->hdr.n_heads;
    const int L      = m->hdr.n_blocks;
    const int F      = m->hdr.hidden_dim;
    const int d_head = m->d_head;
    const int half   = d_head / 2;
    const int T_cur  = pos + 1;
    const float eps  = m->hdr.rms_eps;
    const float scale_att = 1.0f / sqrtf((float)d_head);
    const int nt     = m->num_threads;

    const float *cos_p = m->rope_cos + (size_t)pos * half;
    const float *sin_p = m->rope_sin + (size_t)pos * half;

    /* 1. Embedding lookup */
    q8_embedding_lookup(m->x, &m->token_emb, token_id);

    /* 2. 20 blocos Transformer */
    for (int l = 0; l < L; l++) {
        const WarBlockWeights *b = &m->blocks[l];

        /* --- Sub-bloco MHA --- */
        rmsnorm_f32(m->xb, m->x, b->ln1_w, D, eps);

        q8_matvec(m->q, &b->q_w, m->xb, b->q_b, nt);
        q8_matvec(m->k, &b->k_w, m->xb, b->k_b, nt);
        q8_matvec(m->v, &b->v_w, m->xb, b->v_b, nt);

        apply_rope_split_half(m->q, m->k, H, d_head, cos_p, sin_p);

        /* Escreve K, V na posicao `pos` e computa atencao para todas as cabecas */
        size_t layer_stride = (size_t)H * (size_t)m->max_ctx * (size_t)d_head;
        float *k_layer = m->k_cache + (size_t)l * layer_stride;
        float *v_layer = m->v_cache + (size_t)l * layer_stride;

        #pragma omp parallel for schedule(static) num_threads(nt) if(T_cur > 32)
        for (int h = 0; h < H; h++) {
            size_t head_off = (size_t)h * (size_t)m->max_ctx * (size_t)d_head;
            float *kh_cache = k_layer + head_off;
            float *vh_cache = v_layer + head_off;

            /* Armazena K, V atuais no cache */
            memcpy(kh_cache + (size_t)pos * d_head, m->k + h * d_head, (size_t)d_head * sizeof(float));
            memcpy(vh_cache + (size_t)pos * d_head, m->v + h * d_head, (size_t)d_head * sizeof(float));

            const float *qh = m->q + h * d_head;
            float *scores = m->att_scores + (size_t)h * (size_t)m->max_ctx;

            /* Scores Q . K^T / sqrt(d_head) */
            float max_s = -1e30f;
            for (int t = 0; t < T_cur; t++) {
                float s = dot_f32(qh, kh_cache + (size_t)t * d_head, d_head) * scale_att;
                scores[t] = s;
                if (s > max_s) max_s = s;
            }

            /* Softmax estavel */
            float sum_exp = 0.0f;
            for (int t = 0; t < T_cur; t++) {
                float e = expf(scores[t] - max_s);
                scores[t] = e;
                sum_exp += e;
            }
            float inv_sum = 1.0f / sum_exp;

            /* Soma ponderada de V */
            float *oh = m->attn_out + h * d_head;
            memset(oh, 0, (size_t)d_head * sizeof(float));
            for (int t = 0; t < T_cur; t++) {
                axpy_f32(oh, vh_cache + (size_t)t * d_head, scores[t] * inv_sum, d_head);
            }
        }

        /* Projecao de saida + residual */
        q8_matvec(m->xb, &b->out_w, m->attn_out, b->out_b, nt);
        for (int i = 0; i < D; i++) m->x[i] += m->xb[i];

        /* --- Sub-bloco SwiGLU FFN: w2(w1(x) * silu(w3(x))) --- */
        rmsnorm_f32(m->xb, m->x, b->ln2_w, D, eps);
        q8_matvec(m->h1, &b->w1, m->xb, NULL, nt);
        q8_matvec(m->h3, &b->w3, m->xb, NULL, nt);

        for (int i = 0; i < F; i++) {
            float g = m->h3[i];
            float silu_g = g / (1.0f + expf(-g));
            m->h1[i] *= silu_g;
        }

        q8_matvec(m->xb, &b->w2, m->h1, NULL, nt);
        for (int i = 0; i < D; i++) m->x[i] += m->xb[i];
    }

    if (!compute_logits) return NULL;

    /* 3. RMSNorm final + LM Head compartilhado (Weight Tying Q8_0) */
    rmsnorm_f32(m->xb, m->x, m->ln_f_w, D, eps);
    q8_matvec(m->logits, &m->token_emb, m->xb, NULL, nt);
    return m->logits;
}

/* Nucleo compartilhado de forward em lote (chunks de ate 64 tokens + micro-kernel batch-8) */
static int forward_batch_core(WarModel *m,
                              const int *tokens,
                              int n_tokens,
                              int start_pos,
                              int logits_from,
                              float *out_logits,
                              const int *targets,
                              double *out_nll_sum,
                              int *out_exact_match) {
    if (!m || !tokens || n_tokens <= 0 || start_pos < 0 || start_pos + n_tokens > m->max_ctx) {
        return -1;
    }

    const int D      = m->hdr.d_model;
    const int H      = m->hdr.n_heads;
    const int L      = m->hdr.n_blocks;
    const int F      = m->hdr.hidden_dim;
    const int V      = m->hdr.vocab_size;
    const int d_head = m->d_head;
    const int half   = d_head / 2;
    const float eps  = m->hdr.rms_eps;
    const float scale_att = 1.0f / sqrtf((float)d_head);
    const int nt     = m->num_threads;

    double nll_total = 0.0;
    int all_match = 1;

    for (int offset = 0; offset < n_tokens; offset += m->chunk_cap) {
        int C = n_tokens - offset;
        if (C > m->chunk_cap) C = m->chunk_cap;
        int chunk_pos = start_pos + offset;

        /* 1. Embedding lookup para os C tokens */
        for (int t = 0; t < C; t++) {
            int tid = tokens[offset + t];
            if (tid < 0 || tid >= V) return -1;
            q8_embedding_lookup(m->bx + (size_t)t * D, &m->token_emb, tid);
        }

        /* 2. 20 blocos Transformer em lote */
        for (int l = 0; l < L; l++) {
            const WarBlockWeights *b = &m->blocks[l];

            for (int t = 0; t < C; t++) {
                rmsnorm_f32(m->bxb + (size_t)t * D, m->bx + (size_t)t * D, b->ln1_w, D, eps);
            }

            q8_matmul_batch(m->bq, &b->q_w, m->bxb, b->q_b, C, nt);
            q8_matmul_batch(m->bk, &b->k_w, m->bxb, b->k_b, C, nt);
            q8_matmul_batch(m->bv, &b->v_w, m->bxb, b->v_b, C, nt);

            size_t layer_stride = (size_t)H * (size_t)m->max_ctx * (size_t)d_head;
            float *k_layer = m->k_cache + (size_t)l * layer_stride;
            float *v_layer = m->v_cache + (size_t)l * layer_stride;

            /* RoPE + gravacao no KV-Cache para todos os C tokens */
            for (int t = 0; t < C; t++) {
                int pos_t = chunk_pos + t;
                apply_rope_split_half(
                    m->bq + (size_t)t * D,
                    m->bk + (size_t)t * D,
                    H, d_head,
                    m->rope_cos + (size_t)pos_t * half,
                    m->rope_sin + (size_t)pos_t * half
                );
                for (int h = 0; h < H; h++) {
                    size_t head_off = (size_t)h * (size_t)m->max_ctx * (size_t)d_head;
                    memcpy(k_layer + head_off + (size_t)pos_t * d_head,
                           m->bk + (size_t)t * D + h * d_head,
                           (size_t)d_head * sizeof(float));
                    memcpy(v_layer + head_off + (size_t)pos_t * d_head,
                           m->bv + (size_t)t * D + h * d_head,
                           (size_t)d_head * sizeof(float));
                }
            }

            /* Atencao causal paralela sobre todos os (t, h) */
            int total_th = C * H;
            #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
            for (int th = 0; th < total_th; th++) {
                int t = th / H;
                int h = th % H;
                int T_cur = chunk_pos + t + 1;

                size_t head_off = (size_t)h * (size_t)m->max_ctx * (size_t)d_head;
                const float *kh_cache = k_layer + head_off;
                const float *vh_cache = v_layer + head_off;
                const float *qh = m->bq + (size_t)t * D + h * d_head;
                float *scores = m->att_scores + (size_t)th * (size_t)m->max_ctx;

                float max_s = -1e30f;
                for (int kpos = 0; kpos < T_cur; kpos++) {
                    float s = dot_f32(qh, kh_cache + (size_t)kpos * d_head, d_head) * scale_att;
                    scores[kpos] = s;
                    if (s > max_s) max_s = s;
                }

                float sum_exp = 0.0f;
                for (int kpos = 0; kpos < T_cur; kpos++) {
                    float e = expf(scores[kpos] - max_s);
                    scores[kpos] = e;
                    sum_exp += e;
                }
                float inv_sum = 1.0f / sum_exp;

                float *oh = m->batt_out + (size_t)t * D + h * d_head;
                memset(oh, 0, (size_t)d_head * sizeof(float));
                for (int kpos = 0; kpos < T_cur; kpos++) {
                    axpy_f32(oh, vh_cache + (size_t)kpos * d_head, scores[kpos] * inv_sum, d_head);
                }
            }

            /* Projecao de saida + residual */
            q8_matmul_batch(m->bxb, &b->out_w, m->batt_out, b->out_b, C, nt);
            size_t cd = (size_t)C * (size_t)D;
            for (size_t i = 0; i < cd; i++) m->bx[i] += m->bxb[i];

            /* SwiGLU FFN em lote */
            for (int t = 0; t < C; t++) {
                rmsnorm_f32(m->bxb + (size_t)t * D, m->bx + (size_t)t * D, b->ln2_w, D, eps);
            }
            q8_matmul_batch(m->bh1, &b->w1, m->bxb, NULL, C, nt);
            q8_matmul_batch(m->bh3, &b->w3, m->bxb, NULL, C, nt);

            size_t cf = (size_t)C * (size_t)F;
            #pragma omp parallel for schedule(static) num_threads(nt) if(cf > 16384)
            for (size_t i = 0; i < cf; i++) {
                float g = m->bh3[i];
                m->bh1[i] *= g / (1.0f + expf(-g));
            }

            q8_matmul_batch(m->bxb, &b->w2, m->bh1, NULL, C, nt);
            for (size_t i = 0; i < cd; i++) m->bx[i] += m->bxb[i];
        }

        /* 3. LM Head seletivo apenas para global_t >= logits_from (em lotes de ate 8) */
        if (logits_from >= 0 && logits_from < n_tokens) {
            int local_start = logits_from - offset;
            if (local_start < 0) local_start = 0;
            if (local_start < C) {
                for (int t0 = local_start; t0 < C; t0 += 8) {
                    int bsz = C - t0;
                    if (bsz > 8) bsz = 8;

                    for (int j = 0; j < bsz; j++) {
                        rmsnorm_f32(m->bxb + (size_t)j * D, m->bx + (size_t)(t0 + j) * D, m->ln_f_w, D, eps);
                    }
                    q8_matmul_batch(m->blogits, &m->token_emb, m->bxb, NULL, bsz, nt);

                    for (int j = 0; j < bsz; j++) {
                        int global_idx = (offset + t0 + j) - logits_from;
                        const float *lg = m->blogits + (size_t)j * V;

                        if (out_logits) {
                            memcpy(out_logits + (size_t)global_idx * V, lg, (size_t)V * sizeof(float));
                        }
                        if (offset + t0 + j == n_tokens - 1) {
                            memcpy(m->logits, lg, (size_t)V * sizeof(float));
                        }
                        if (targets) {
                            int tgt = targets[global_idx];
                            float max_v = lg[0];
                            int argmax = 0;
                            for (int i = 1; i < V; i++) {
                                if (lg[i] > max_v) { max_v = lg[i]; argmax = i; }
                            }
                            if (argmax != tgt) all_match = 0;
                            double sum_e = 0.0;
                            #pragma omp parallel for reduction(+:sum_e) schedule(static) num_threads(nt)
                            for (int i = 0; i < V; i++) {
                                sum_e += (double)expf(lg[i] - max_v);
                            }
                            double log_z = (double)max_v + log(sum_e);
                            nll_total += log_z - (double)lg[tgt];
                        }
                    }
                }
            }
        }
    }

    if (out_nll_sum) *out_nll_sum = nll_total;
    if (out_exact_match) *out_exact_match = all_match;
    return 0;
}

int war_forward_batch(WarModel *m,
                      const int *tokens,
                      int n_tokens,
                      int start_pos,
                      int logits_from,
                      float *out_logits) {
    return forward_batch_core(m, tokens, n_tokens, start_pos, logits_from, out_logits, NULL, NULL, NULL);
}

int war_eval_nll(WarModel *m,
                 const int *tokens,
                 int n_tokens,
                 int start_pos,
                 int score_from,
                 const int *targets,
                 double *out_nll_sum,
                 int *out_exact_match) {
    return forward_batch_core(m, tokens, n_tokens, start_pos, score_from, NULL, targets, out_nll_sum, out_exact_match);
}

const float *war_prefill(WarModel *m, const int *tokens, int n_tokens, int start_pos) {
    if (!m || !tokens || n_tokens <= 0) return NULL;
    if (n_tokens == 1) {
        return war_forward_token(m, tokens[0], start_pos, 1);
    }
    if (forward_batch_core(m, tokens, n_tokens, start_pos, n_tokens - 1, NULL, NULL, NULL, NULL) != 0) {
        return NULL;
    }
    return m->logits;
}

/* =========================================================================
 * 6. AMOSTRAGEM EM C PURO (TEMP + MIN-P + TOP-K + TOP-P + REP PENALTY)
 * ========================================================================= */

typedef struct {
    int   id;
    float prob;
} ProbPair;

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const ProbPair *)a)->prob;
    float pb = ((const ProbPair *)b)->prob;
    return (pa < pb) - (pa > pb);
}

static inline float rng_uniform(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return (float)((x * 2685821657736338717ULL) >> 40) / 16777216.0f;
}

int war_sample(WarModel *m,
               const float *logits,
               const int *recent_tokens, int n_recent,
               float temperature,
               int top_k,
               float top_p,
               float min_p,
               float rep_penalty,
               uint64_t *rng_state) {
    const int V = m->hdr.vocab_size;
    float *buf = m->sample_buf;
    memcpy(buf, logits, (size_t)V * sizeof(float));

    /* Penalidade de repeticao nos tokens recentes (evita duplicatas) */
    if (rep_penalty != 1.0f && recent_tokens && n_recent > 0) {
        for (int i = 0; i < n_recent; i++) {
            int tid = recent_tokens[i];
            if (tid < 0 || tid >= V) continue;
            /* Evita penalizar o mesmo token duas vezes */
            int seen = 0;
            for (int j = 0; j < i; j++) {
                if (recent_tokens[j] == tid) { seen = 1; break; }
            }
            if (seen) continue;
            buf[tid] = (buf[tid] < 0.0f) ? (buf[tid] * rep_penalty) : (buf[tid] / rep_penalty);
        }
    }

    /* Greedy puro */
    if (temperature <= 0.0f) {
        int best = 0;
        float best_v = buf[0];
        for (int i = 1; i < V; i++) {
            if (buf[i] > best_v) { best_v = buf[i]; best = i; }
        }
        return best;
    }

    /* Softmax com temperatura */
    float inv_t = 1.0f / temperature;
    float max_l = -1e30f;
    for (int i = 0; i < V; i++) {
        buf[i] *= inv_t;
        if (buf[i] > max_l) max_l = buf[i];
    }

    float sum = 0.0f;
    float max_p = 0.0f;
    for (int i = 0; i < V; i++) {
        float p = expf(buf[i] - max_l);
        buf[i] = p;
        sum += p;
        if (p > max_p) max_p = p;
    }
    float inv_sum = 1.0f / sum;
    max_p *= inv_sum;

    /* Filtro rapido Min-P: coleta apenas candidatos relevantes (reduz V=151k para ~5-80!) */
    float cutoff = (min_p > 0.0f) ? (min_p * max_p) : 1e-6f;
    ProbPair cands[4096];
    int n_cands = 0;
    for (int i = 0; i < V; i++) {
        float p = buf[i] * inv_sum;
        if (p >= cutoff && n_cands < 4096) {
            cands[n_cands].id = i;
            cands[n_cands].prob = p;
            n_cands++;
        }
    }

    if (n_cands == 0) {
        int best = 0;
        for (int i = 1; i < V; i++) if (buf[i] > buf[best]) best = i;
        return best;
    }

    qsort(cands, (size_t)n_cands, sizeof(ProbPair), cmp_prob_desc);

    if (top_k > 0 && top_k < n_cands) n_cands = top_k;

    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int keep = 0;
        for (int i = 0; i < n_cands; i++) {
            cum += cands[i].prob;
            keep = i + 1;
            if (cum >= top_p) break;
        }
        n_cands = keep;
    }

    float total = 0.0f;
    for (int i = 0; i < n_cands; i++) total += cands[i].prob;

    float r = rng_uniform(rng_state) * total;
    float acc = 0.0f;
    for (int i = 0; i < n_cands; i++) {
        acc += cands[i].prob;
        if (r <= acc) return cands[i].id;
    }
    return cands[n_cands - 1].id;
}
