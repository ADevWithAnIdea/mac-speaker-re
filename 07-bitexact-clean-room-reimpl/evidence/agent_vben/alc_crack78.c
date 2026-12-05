
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void run_bqm1(const double *c5m, int M, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c5m, (vDSP_Length)M, 1);
    size_t pos = 0;
    while (pos < n) {
        size_t ch = (n - pos < bs) ? (n - pos) : bs;
        const float *ip[1] = { x + pos };
        float *op[1] = { y + pos };
        vDSP_biquadm(s, ip, 1, op, 1, (vDSP_Length)ch);
        pos += ch;
    }
    vDSP_biquadm_DestroySetup(s);
}

static inline float update_1p(float s, float x, float a, float b, int fmode) {
    switch (fmode) {
        case 0: return s + a * (x - s);
        case 1: return fmaf(a, x - s, s);
        case 2: return b * s + a * x;
        case 3: return fmaf(b, s, a * x);
        case 4: return fmaf(a, x, b * s);
        case 5: return x + b * (s - x);
        case 6: return fmaf(b, s - x, x);
        case 7: return x - b * (x - s);
        case 8: return fmaf(-b, x - s, x);
        case 9: return (float)((double)s + (double)a * ((double)x - (double)s));
        case 10: return (float)((double)b * (double)s + (double)a * (double)x);
        default: return s + a * (x - s);
    }
}

typedef struct {
    float s1, s2;
    int hold;
    float a_att, b_att, a_rel, b_rel;
    int hold_n;
    float thresh;
    int fmode1, fmode2;
    int c2_mode; // 0: s1_old > s2, 1: s1_new > s2, 2: always att on ax>s1, 3: ax > s2
    int s1_rel_zero; // 0: decay toward ax, 1: decay toward 0 (b_rel * s1)
} EnvCfg;

static inline float env_step(EnvCfg *e, float x) {
    float ax = fabsf(x);
    float s1_old = e->s1;
    if (ax > e->s1) {
        e->s1 = update_1p(e->s1, ax, e->a_att, e->b_att, e->fmode1);
        int use_att;
        if (e->c2_mode == 0) use_att = (s1_old > e->s2);
        else if (e->c2_mode == 1) use_att = (e->s1 > e->s2);
        else if (e->c2_mode == 2) use_att = 1;
        else use_att = (ax > e->s2);
        float a2 = use_att ? e->a_att : e->a_rel;
        float b2 = use_att ? e->b_att : e->b_rel;
        e->s2 = update_1p(e->s2, e->s1, a2, b2, e->fmode2);
        e->hold = e->hold_n;
    } else {
        if (e->hold > 0) {
            if (ax > e->thresh * e->s1) {
                e->hold = e->hold_n;
            } else {
                e->hold--;
            }
        } else {
            if (e->s1_rel_zero) {
                e->s1 = e->b_rel * e->s1;
            } else {
                e->s1 = update_1p(e->s1, ax, e->a_rel, e->b_rel, e->fmode1);
            }
        }
        e->s2 = update_1p(e->s2, e->s1, e->a_rel, e->b_rel, e->fmode2);
    }
    return e->s2;
}

void run_m3_variant(
    const float *y8, size_t n8,
    const int *chunks8, size_t n_chunks,
    const double *c_pre, int m_pre,
    const double *c_post, int m_post,
    const double *c_ai, int m_ai,
    size_t n48, size_t bs48,
    float a_att, float b_att, float a_rel, float b_rel,
    int hold_n, float thresh,
    int fmode1, int fmode2, int c2_mode, int s1_rel_zero,
    int div_mode, // 0: y*(1/d), 1: y/d
    float *out48
) {
    EnvCfg ein = { 0.001f, 0.001f, hold_n, a_att, b_att, a_rel, b_rel, hold_n, thresh, fmode1, fmode2, c2_mode, s1_rel_zero };
    EnvCfg eout = { 0.001f, 0.001f, hold_n, a_att, b_att, a_rel, b_rel, hold_n, thresh, fmode1, fmode2, c2_mode, s1_rel_zero };

    float *u8 = (float *)malloc(n8 * sizeof(float));
    float *ei8 = (float *)malloc(n8 * sizeof(float));
    float *pre8 = (float *)malloc(n8 * sizeof(float));
    float *sg8 = (float *)malloc(n8 * sizeof(float));
    float *wet8 = (float *)malloc(n8 * sizeof(float));

    vDSP_biquadm_Setup s_pre = vDSP_biquadm_CreateSetup(c_pre, (vDSP_Length)m_pre, 1);
    vDSP_biquadm_Setup s_post = vDSP_biquadm_CreateSetup(c_post, (vDSP_Length)m_post, 1);

    float z_pre = 0.0f, z_post = 0.0f;
    size_t k0 = 0;
    for (size_t c = 0; c < n_chunks; c++) {
        size_t ch = (size_t)chunks8[c];
        if (ch == 0) continue;
        for (size_t i = 0; i < ch; i++) {
            float y = y8[k0 + i];
            float ei = env_step(&ein, y);
            ei8[k0 + i] = ei;
            float d = (ei > 0.05f) ? ei : 0.05f;
            float u = (div_mode == 0) ? (y * (1.0f / d)) : (y / d);
            if (u > 1.2f) u = 1.2f;
            else if (u < -1.2f) u = -1.2f;
            u8[k0 + i] = 0.8f * u;
        }
        int cnt = (int)ch;
        vvtanhf(u8 + k0, u8 + k0, &cnt);
        for (size_t i = 0; i < ch; i++) u8[k0 + i] *= 3.8f;

        const float *ip[1] = { u8 + k0 };
        float *op[1] = { pre8 + k0 };
        vDSP_biquadm(s_pre, ip, 1, op, 1, (vDSP_Length)ch);

        // odd_p6=1, wet_pol=-1
        for (size_t i = 0; i < ch; i++) {
            float cur = -pre8[k0 + i];
            pre8[k0 + i] = z_pre;
            z_pre = cur;
        }
        for (size_t i = 0; i < ch; i++) {
            float sp = pre8[k0 + i];
            float eo = env_step(&eout, sp);
            float d = (eo > 0.05f) ? eo : 0.05f;
            float g = ei8[k0 + i] / d;
            sg8[k0 + i] = sp * g;
        }
        const float *ip2[1] = { sg8 + k0 };
        float *op2[1] = { wet8 + k0 };
        vDSP_biquadm(s_post, ip2, 1, op2, 1, (vDSP_Length)ch);
        // odd_p5=1
        for (size_t i = 0; i < ch; i++) {
            float cur = wet8[k0 + i];
            wet8[k0 + i] = z_post;
            z_post = cur;
        }
        k0 += ch;
    }

    float *up = (float *)calloc(n48, sizeof(float));
    for (size_t i = 0; i < n8; i++) up[i * 6] = 6.0f * wet8[i];
    run_bqm1(c_ai, m_ai, up, out48, n48, bs48);

    vDSP_biquadm_DestroySetup(s_pre);
    vDSP_biquadm_DestroySetup(s_post);
    free(u8); free(ei8); free(pre8); free(sg8); free(wet8); free(up);
}
