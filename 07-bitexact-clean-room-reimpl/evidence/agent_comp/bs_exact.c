
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
extern void lsm_biquad_init(void *q, float b0, float b1, float b2, float a1, float a2);
extern void lsm_biquad_process_block(void *q, const float *in, float *out, size_t n);

static inline float eval_bs_mode(const float knots[11], float pk, int log_m, int bs_m) {
    float db;
    if (pk <= 1e-5f) db = -100.0f;
    else if (log_m == 0) db = 20.0f * log10f(pk);
    else if (log_m == 1) db = (float)(20.0 * log10((double)pk));
    else if (log_m == 2) db = 6.020599913279624f * log2f(pk);
    else db = 8.685889638065037f * logf(pk);
    if (db < -100.0f) db = -100.0f;
    if (db > 20.0f) db = 20.0f;
    float t = (db + 100.0f) * (1.0f / 12.0f);
    if (bs_m == 0) t = (db + 100.0f) / 12.0f;
    int k = (int)floorf(t);
    if (k >= 10) k = 9;
    float u = t - (float)k;
    int i0 = k - 1; if (i0 < 0) i0 = 0;
    int i1 = k, i2 = k + 1, i3 = k + 2; if (i3 > 10) i3 = 10;
    float y0 = knots[i0], y1 = knots[i1], y2 = knots[i2], y3 = knots[i3];
    if (bs_m == 0) {
        /* original */
        float om = 1.0f - u;
        return ((om*om*om)*(1.0f/6.0f))*y0 + ((3*u*u*u - 6*u*u + 4)*(1.0f/6.0f))*y1
             + ((-3*u*u*u + 3*u*u + 3*u + 1)*(1.0f/6.0f))*y2 + ((u*u*u)*(1.0f/6.0f))*y3;
    } else if (bs_m == 1) {
        /* divide by 6 once */
        float om = 1.0f - u;
        float u2 = u * u, u3 = u2 * u;
        return (om*om*om*y0 + (3.0f*u3 - 6.0f*u2 + 4.0f)*y1 + (-3.0f*u3 + 3.0f*u2 + 3.0f*u + 1.0f)*y2 + u3*y3) / 6.0f;
    } else if (bs_m == 2) {
        /* Horner in u with c0..c3 */
        float c0 = (y0 + 4.0f*y1 + y2) * (1.0f/6.0f);
        float c1 = (-3.0f*y0 + 3.0f*y2) * (1.0f/6.0f);
        float c2 = (3.0f*y0 - 6.0f*y1 + 3.0f*y2) * (1.0f/6.0f);
        float c3 = (-y0 + 3.0f*y1 - 3.0f*y2 + y3) * (1.0f/6.0f);
        return ((c3*u + c2)*u + c1)*u + c0;
    } else if (bs_m == 3) {
        /* Horner with FMA */
        float c0 = (y0 + 4.0f*y1 + y2) / 6.0f;
        float c1 = (y2 - y0) * 0.5f;
        float c2 = (y0 - 2.0f*y1 + y2) * 0.5f;
        float c3 = (-y0 + 3.0f*y1 - 3.0f*y2 + y3) / 6.0f;
        return fmaf(fmaf(fmaf(c3, u, c2), u, c1), u, c0);
    } else if (bs_m == 4) {
        /* double evaluation -> float32 */
        double ud = (double)u, om = 1.0 - ud;
        double B0 = (om*om*om)/6.0;
        double B1 = (3*ud*ud*ud - 6*ud*ud + 4)/6.0;
        double B2 = (-3*ud*ud*ud + 3*ud*ud + 3*ud + 1)/6.0;
        double B3 = (ud*ud*ud)/6.0;
        return (float)(B0*y0 + B1*y1 + B2*y2 + B3*y3);
    } else {
        /* dB-space B-spline?! No, we already proved linear-space B-spline! Try de Boor / Cox-de Boor! */
        float c0 = (y0 + 4.0f*y1 + y2);
        float c1 = 3.0f*(y2 - y0);
        float c2 = 3.0f*(y0 - 2.0f*y1 + y2);
        float c3 = -y0 + 3.0f*y1 - 3.0f*y2 + y3;
        return (((c3*u + c2)*u + c1)*u + c0) / 6.0f;
    }
}

void test_wire_b0(double thresh, double ratio, double gr, double mk_db,
                  int log_m, int bs_m, int qb_m, int knot_f32,
                  const float *in2, float *out2, size_t n) {
    const double fs = 48000.0;
    float knots[11];
    double slope = 1.0 - 1.0 / ratio;
    double mk_lin = pow(10.0, mk_db / 20.0);
    for (int j=0;j<11;j++) {
        double x = -100.0 + 12.0 * j;
        double gdb = (x > thresh) ? fmax(gr, -slope * (x - thresh)) : 0.0;
        if (knot_f32) knots[j] = powf(10.0f, (float)(gdb + mk_db) / 20.0f);
        else knots[j] = (float)(pow(10.0, gdb / 20.0) * mk_lin);
    }
    float w48[48], w48_rev[48];
    for (int i=0;i<48;i++) w48[i] = (float)sin(M_PI*(i+1)/49.0);
    float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    for (int i=0;i<48;i++) w48_rev[47-i] = w48[i];

    double k50 = tan(M_PI*50.0/fs);
    float b0_50 = (float)(k50/(1.0+k50)), a1_50 = (float)((k50-1.0)/(1.0+k50));
    __attribute__((aligned(16))) char bq50[2048];
    lsm_biquad_init(bq50, b0_50, b0_50, 0.0f, a1_50, 0.0f);

    float pk_ring[481] = {0}; int rp = 0;
    float *g_in = malloc((47 + n) * 4), *gf = malloc(n * 4), *gs = malloc(n * 4);
    for (int i=0;i<47;i++) g_in[i] = 1.0f;
    for (size_t i=0;i<n;i++) {
        float pk = fmaxf(fabsf(in2[2*i]), fabsf(in2[2*i+1]));
        pk_ring[rp] = pk; rp = (rp + 1 == 481) ? 0 : rp + 1;
        float mpk = 0.0f;
        for (int j=0;j<481;j++) if (pk_ring[j] > mpk) mpk = pk_ring[j];
        g_in[47 + i] = eval_bs_mode(knots, mpk, log_m, bs_m);
    }
    vDSP_conv(g_in, 1, w48_rev, 1, gf, 1, n, 48);
    lsm_biquad_process_block(bq50, gf, gs, n);
    for (size_t i=0;i<n;i++) {
        float f = gf[i], s = gs[i], g_out;
        if (f < s && s > 1e-20f) {
            float r = f / s, r2 = r * r;
            if (qb_m == 0) g_out = f + r2 * (s - f);
            else if (qb_m == 1) g_out = fmaf(r2, s - f, f);
            else g_out = fmaf(1.0f - r2, f, r2 * s);
        } else g_out = s;
        out2[2*i] = in2[2*i] * g_out;
        out2[2*i+1] = in2[2*i+1] * g_out;
    }
    free(g_in); free(gf); free(gs);
}
