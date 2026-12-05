#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static float EXPM1_C[6];

static inline float eval_p0(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]), c[0]);
    return fmaf(r2, p, r);
}

static inline float cr_vvexpm1f_pos(float u) {
    const float inv_ln2 = u2f(0x3fb8aa3bu);
    const float ln2_hi  = u2f(0x3f317000u);
    const float ln2_lo  = u2f(0x3805fdf4u);
    float kf = rintf(u * inv_ln2);
    int ki = (int)kf;
    float r = fmaf(-kf, ln2_lo, fmaf(-kf, ln2_hi, u));
    float p = eval_p0(r, EXPM1_C);
    if (ki == 0) return p;
    float scale = u2f((uint32_t)((ki + 127) << 23));
    return fmaf(scale, 1.0f + p, -1.0f);
}

static uint32_t SAT_THRESH = 0x41102cb4u;

static inline float cr_vvtanhf_elem(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    uint32_t sgn = ux & 0x80000000u;

    if (ax >= 0x7f800000u) {
        if (ax > 0x7f800000u) return x + x;
        return u2f(sgn | 0x3f800000u);
    }
    if (ax >= SAT_THRESH) {
        return u2f(sgn | 0x3f800000u);
    }
    if (ax < 0x333504f4u) {
        return x;
    }
    float fx = u2f(ax);
    float m = cr_vvexpm1f_pos(2.0f * fx);
    float r = m / (m + 2.0f);
    return u2f(f2u(r) | sgn);
}

typedef struct {
    uint64_t start, end;
    uint64_t diffs;
    uint32_t first_u[5], first_g[5], first_r[5];
    int nf;
} VTask;

static void *vworker(void *arg) {
    VTask *t = (VTask *)arg;
    const int CHUNK = 32768;
    float *in = malloc(CHUNK * sizeof(float));
    float *out = malloc(CHUNK * sizeof(float));
    uint64_t diffs = 0;
    int nf = 0;
    for (uint64_t u = t->start; u < t->end; u += CHUNK) {
        int k = (t->end - u < (uint64_t)CHUNK) ? (int)(t->end - u) : CHUNK;
        for (int i = 0; i < k; i++) in[i] = u2f((uint32_t)(u + i));
        vvtanhf(out, in, &k);
        for (int i = 0; i < k; i++) {
            float g = cr_vvtanhf_elem(in[i]);
            uint32_t ug = f2u(g), ur = f2u(out[i]);
            if (ug != ur) {
                diffs++;
                if (nf < 5) {
                    t->first_u[nf] = (uint32_t)(u + i);
                    t->first_g[nf] = ug;
                    t->first_r[nf] = ur;
                    nf++;
                }
            }
        }
    }
    free(in); free(out);
    t->diffs = diffs;
    t->nf = nf;
    return NULL;
}

int main(void) {
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));

    // 1. Find exact last x where vvtanhf(x) != 1.0f!
    uint32_t last_non_one = 0;
    for (uint32_t u = 0x410a0000u; u <= 0x42000000u; u += CHUNK) {
        int k = CHUNK;
        for (int i = 0; i < k; i++) in[i] = u2f(u + i);
        vvtanhf(ym, in, &k);
        for (int i = 0; i < k; i++) if (ym[i] != 1.0f) last_non_one = u + i;
    }
    SAT_THRESH = last_non_one + 1;
    printf("vvtanhf last != 1.0f: 0x%08x (%.9g), SAT_THRESH = 0x%08x (%.9g)\n",
           last_non_one, u2f(last_non_one), SAT_THRESH, u2f(SAT_THRESH));

    // 2. Collect ALL misses of BOTH c1 (19 misses) and c2 (229 misses) + 2000 random!
    float c1[6] = { 0.5f, u2f(0x3e2aaaaa), u2f(0x3d2aa9c1), u2f(0x3c088908), u2f(0x3ab743ce), u2f(0x39506955) };
    float c2[6] = { 0.5f, u2f(0x3e2aaaaa), u2f(0x3d2aa9c1), u2f(0x3c088908), u2f(0x3ab743ca), u2f(0x39506a2c) };
    uint32_t pu[10000], py[10000];
    size_t np = 0;
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? f2u(0.05f) : f2u(-0.05f);
        uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
        for (uint32_t u = a; u <= b; u += CHUNK) {
            int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) {
                uint32_t r = f2u(ym[i]);
                if (f2u(eval_p0(in[i], c1)) != r || f2u(eval_p0(in[i], c2)) != r || ((u + i) % 39989 == 0)) {
                    if (np < 10000) { pu[np] = u + i; py[np] = r; np++; }
                }
            }
        }
    }
    printf("Bracketed polish set: %zu pts\n", np);

    uint64_t bm = np + 1;
    for (int k = 0; k < 6; k++) EXPM1_C[k] = c1[k];
    for (uint32_t u6 = 0x3ab743c8u; u6 <= 0x3ab743d8u; u6++) {
        for (uint32_t u7 = 0x39506800u; u7 <= 0x39506b00u; u7++) {
            float tc[6] = {0.5f, c1[1], c1[2], c1[3], u2f(u6), u2f(u7)};
            uint64_t m = 0;
            for (size_t i = 0; i < np; i++) {
                if (f2u(eval_p0(u2f(pu[i]), tc)) != py[i]) { m++; if (m >= bm) break; }
            }
            if (m < bm) {
                bm = m;
                for (int k = 0; k < 6; k++) EXPM1_C[k] = tc[k];
                printf("  NEW BEST m=%llu: u6=0x%08x u7=0x%08x\n", bm, u6, u7);
                if (bm == 0) goto found;
            }
        }
    }
found:
    printf("EXPM1_C = [0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
           f2u(EXPM1_C[0]), f2u(EXPM1_C[1]), f2u(EXPM1_C[2]),
           f2u(EXPM1_C[3]), f2u(EXPM1_C[4]), f2u(EXPM1_C[5]));

    // Check exhaustive vvexpm1f on k=0 and k!=0 [0, 18.0]
    {
        uint64_t ex0 = 0, exk = 0;
        for (int sgn = 0; sgn < 2; sgn++) {
            uint32_t a = (sgn == 0) ? 0x32800000u : 0xb2800000u;
            uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
            for (uint32_t u = a; u <= b; u += CHUNK) {
                int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
                for (int i = 0; i < k; i++) in[i] = u2f(u + i);
                vvexpm1f(ym, in, &k);
                for (int i = 0; i < k; i++) if (f2u(eval_p0(in[i], EXPM1_C)) != f2u(ym[i])) ex0++;
            }
        }
        for (uint32_t u = 0x3eb17219u; u <= f2u(18.0f); u += CHUNK) {
            int k = (f2u(18.0f) - u + 1 < (uint32_t)CHUNK) ? (int)(f2u(18.0f) - u + 1) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) if (f2u(cr_vvexpm1f_pos(in[i])) != f2u(ym[i])) exk++;
        }
        printf("VVEXPM1F EXHAUSTIVE k=0 misses = %llu | k!=0 [0.34657, 18.0] misses = %llu\n\n", ex0, exk);
    }

    // Exhaustive ALL 2^32 (4,294,967,296) float32 test of cr_vvtanhf!!
    const int NT = 8;
    pthread_t th[8];
    VTask tasks[8];
    uint64_t span = (1ULL << 32) / NT;
    for (int i = 0; i < NT; i++) {
        tasks[i].start = i * span;
        tasks[i].end = (i == NT - 1) ? (1ULL << 32) : (i + 1) * span;
        pthread_create(&th[i], NULL, vworker, &tasks[i]);
    }
    uint64_t total_diffs = 0;
    for (int i = 0; i < NT; i++) {
        pthread_join(th[i], NULL);
        total_diffs += tasks[i].diffs;
        for (int j = 0; j < tasks[i].nf; j++) {
            printf("  VVTANHF DIFF x=0x%08x (%.9g): got=0x%08x ref=0x%08x\n",
                   tasks[i].first_u[j], u2f(tasks[i].first_u[j]), tasks[i].first_g[j], tasks[i].first_r[j]);
        }
    }
    printf("VVTANHF EXHAUSTIVE ALL 2^32 (4,294,967,296) FLOAT32 INPUTS: diffs = %llu\n", total_diffs);

    free(in); free(ym);
    return 0;
}
