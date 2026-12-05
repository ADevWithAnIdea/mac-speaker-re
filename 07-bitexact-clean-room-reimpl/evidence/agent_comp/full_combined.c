
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
extern void lsm_biquad_init(void *q, float b0, float b1, float b2, float a1, float a2);
extern void lsm_biquad_process_block(void *q, const float *in, float *out, size_t n);

typedef struct { float b0, b1, b2, a1, a2, z1, z2; } Bq;
static void bq_process(Bq *q, const float *x, float *y, size_t n) {
    float b0=q->b0, b1=q->b1, b2=q->b2, a1=q->a1, a2=q->a2, z1=q->z1, z2=q->z2;
    for (size_t i=0; i<n; i++) {
        float xi = x[i];
        float yi = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
        z2 = fmaf(-a2, yi, b2 * xi);
        y[i] = yi;
    }
    q->z1 = z1; q->z2 = z2;
}
static inline float bq_step(Bq *q, float x) {
    float y = fmaf(q->b0, x, q->z1);
    q->z1 = fmaf(-q->a1, y, fmaf(q->b1, x, q->z2));
    q->z2 = fmaf(-q->a2, y, q->b2 * x);
    return y;
}
static Bq make_xover_bq(uint32_t b0_hex, int sign_b1, uint32_t a1_hex, uint32_t a2_hex, float gain) {
    union { uint32_t u; float f; } u0 = {b0_hex}, u1 = {a1_hex}, u2 = {a2_hex};
    return (Bq){u0.f*gain, (sign_b1*2.0f*u0.f)*gain, u0.f*gain, u1.f, u2.f, 0.0f, 0.0f};
}
static Bq make_ap_bq(uint32_t a1_hex, uint32_t a2_hex) {
    union { uint32_t u; float f; } u1 = {a1_hex}, u2 = {a2_hex};
    return (Bq){u2.f, u1.f, 1.0f, u1.f, u2.f, 0.0f, 0.0f};
}
static void make_peaking_ii_alpha(Bq *q, double fp, double Qp, double G, double alpha, double fs) {
    double w0 = 2.0 * M_PI * fp / fs;
    double sig = w0 / (2.0 * Qp);
    double wd = w0 * sqrt(1.0 - 1.0 / (4.0 * Qp * Qp));
    double r = exp(-sig);
    double a1 = -2.0 * r * cos(wd);
    double a2 = r * r;
    double c = (G - 1.0) * (w0 / Qp);
    double z1c = -r * (cos(wd) + (sig / wd) * sin(wd));
    double b0 = 1.0 + (1.0 - alpha) * c;
    double b1 = a1 + c * (z1c - alpha * a1);
    double b2 = a2 - alpha * c * a2;
    double dc = (b0 + b1 + b2) / (1.0 + a1 + a2);
    *q = (Bq){(float)(b0/dc), (float)(b1/dc), (float)(b2/dc), (float)a1, (float)a2, 0.0f, 0.0f};
}
static inline float eval_bspline(const float knots[11], float pk) {
    float db = (pk > 1e-5f) ? (20.0f * log10f(pk)) : -100.0f;
    if (db < -100.0f) db = -100.0f;
    if (db > 20.0f) db = 20.0f;
    float t = (db + 100.0f) / 12.0f;
    int k = (int)floorf(t); if (k >= 10) k = 9;
    float u = t - (float)k;
    int i0 = k - 1; if (i0 < 0) i0 = 0;
    int i1 = k, i2 = k + 1, i3 = k + 2; if (i3 > 10) i3 = 10;
    float om = 1.0f - u;
    float B0 = (om * om * om) * (1.0f / 6.0f);
    float B1 = (3.0f*u*u*u - 6.0f*u*u + 4.0f) * (1.0f / 6.0f);
    float B2 = (-3.0f*u*u*u + 3.0f*u*u + 3.0f*u + 1.0f) * (1.0f / 6.0f);
    float B3 = (u * u * u) * (1.0f / 6.0f);
    return B0*knots[i0] + B1*knots[i1] + B2*knots[i2] + B3*knots[i3];
}
static inline float sat_f1(float x) {
    if (x > 2.96504f) x = 2.96504f;
    else if (x < -2.96504f) x = -2.96504f;
    return x * (1.0117267370223999f - 0.15342140197753906f * (x * x));
}

void run_full_combined(int band_mask, int use_ovs, int use_sat,
                       double f_rat, double Qp, double G, double alpha,
                       const float *in2, float *out2, size_t n) {
    const double fs = 48000.0;
    const double f0 = 200.00006103515625, f1 = 1102.7935791015625, f2 = 7982.1142578125;
    float in_g = (float)pow(10.0, -10.0/20.0), out_g = (float)pow(10.0, 14.5/20.0);
    float bg[4] = {1.0f, (float)pow(10.0,-0.5/20.0), (float)pow(10.0,-0.20000000298023224/20.0), (float)pow(10.0,-1.5/20.0)};
    double bwc[4] = {100.0/f0, 900.0/(f1-f0), 9000.0/(f2-f1), 10000.0/(20000.0-f2)};
    double thr[4] = {-34.837528228759766, -24.99478530883789, -19.35447883605957, -28.391326904296875};
    double rat[4] = {4.5, 4.699999809265137, 3.299999952316284, 2.299999952316284};
    double gr[4]  = {-20.546785354614258, -20.54106330871582, -19.826005935668945, -17.725563049316406};
    double mk[4]  = {2.200002670288086, 2.049999237060547, 0.6999993324279785, 0.0};
    double flo[4] = {0.0, f0, f1, f2}, fhi[4] = {f0, f1, f2, 0.0};
    const int strides[4] = {1, 2, 4, 4}, holds[4] = {480, 384, 96, 48};

    float w48[48], w48_rev[48];
    for (int i=0;i<48;i++) w48[i] = (float)sin(M_PI*(i+1)/49.0);
    float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48);
    vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    for (int i=0;i<48;i++) w48_rev[47-i] = w48[i];

    double k50 = tan(M_PI*50.0/fs);
    float b0_50 = (float)(k50/(1.0+k50)), a1_50 = (float)((k50-1.0)/(1.0+k50));

    float *x[2], *lo[2], *hi[2], *b[4][2], *r[4][2], *s01[2], *s23[2];
    for (int c=0;c<2;c++){
        x[c]=malloc(n*4); lo[c]=malloc(n*4); hi[c]=malloc(n*4); s01[c]=malloc(n*4); s23[c]=malloc(n*4);
        for (int k=0;k<4;k++){ b[k][c]=malloc(n*4); r[k][c]=malloc(n*4); }
        for (size_t i=0;i<n;i++) x[c][i] = in2[2*i+c] * in_g;
        Bq lp1 = make_xover_bq(0x3b9aad80, +1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq hp1 = make_xover_bq(0x3f6727c9, -1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq lp0 = make_xover_bq(0x39306800, +1, 0xbffb42ee, 0x3f76b1f6, bg[0]);
        Bq hp0 = make_xover_bq(0x3f7b4df3, -1, 0xbffb42ee, 0x3f76b1f6, bg[1]);
        Bq lp2 = make_xover_bq(0x3e1e35d2, +1, 0xbf1f7f6a, 0x3e76d4ed, bg[2]);
        Bq hp2 = make_xover_bq(0x3eee9a52, -1, 0xbf1f7f6a, 0x3e76d4ed, bg[3]);
        bq_process(&lp1, x[c], lo[c], n); bq_process(&hp1, x[c], hi[c], n);
        bq_process(&lp0, lo[c], b[0][c], n); bq_process(&hp0, lo[c], b[1][c], n);
        bq_process(&lp2, hi[c], b[2][c], n); bq_process(&hp2, hi[c], b[3][c], n);
    }

    float *g_in_buf = malloc((47 + n) * 4);
    float *gf_buf = malloc(n * 4);
    float *gs_buf = malloc(n * 4);

    for (int k=0;k<4;k++){
        if (!(band_mask & (1<<k))) { memset(b[k][0],0,n*4); memset(b[k][1],0,n*4); continue; }
        int s = strides[k], H = holds[k]/s + 1;
        float knots[11];
        double slope = 1.0 - 1.0/rat[k], mk_lin = pow(10.0, mk[k]/20.0);
        for (int j=0;j<11;j++){
            double xv = -100.0 + 12.0*j;
            double gdb = (xv > thr[k]) ? fmax(gr[k], -slope*(xv - thr[k])) : 0.0;
            knots[j] = (float)(pow(10.0, gdb/20.0) * mk_lin);
        }
        double tau = (50.0 * 0.001 * fs) / (double)s;
        float fa = expf(-1.0f / (float)tau);
        float fb = 1.0f - fa;
        Bq ovs_bq[2][2]; int n_ovs = 0;
        if (use_ovs) {
            if (flo[k] > 0.0) { for (int c=0;c<2;c++) make_peaking_ii_alpha(&ovs_bq[c][n_ovs], flo[k]/f_rat, Qp, G, alpha, fs); n_ovs++; }
            if (fhi[k] > 0.0) { for (int c=0;c<2;c++) make_peaking_ii_alpha(&ovs_bq[c][n_ovs], fhi[k]*f_rat, Qp, G, alpha, fs); n_ovs++; }
        }
        float *pk_ring = calloc((size_t)H, 4);
        int ring_pos = 0;
        float g_rel = 1.0f, g_rel_prev = 1.0f;
        for (int i=0;i<47;i++) g_in_buf[i] = 1.0f;
        for (size_t i=0;i<n;i++){
            float dL = b[k][0][i], dR = b[k][1][i];
            for (int e=0;e<n_ovs;e++) { dL = bq_step(&ovs_bq[0][e], dL); dR = bq_step(&ovs_bq[1][e], dR); }
            int sub = (int)(i % (size_t)s);
            if (sub == 0){
                float pk = fmaxf(fabsf(dL), fabsf(dR));
                pk_ring[ring_pos] = pk;
                ring_pos = (ring_pos + 1 == H) ? 0 : ring_pos + 1;
                float mpk = 0.0f;
                for (int j=0;j<H;j++) if (pk_ring[j] > mpk) mpk = pk_ring[j];
                float gt = eval_bspline(knots, mpk * (float)bwc[k]);
                g_rel_prev = g_rel;
                if (gt < g_rel) g_rel = gt;
                else g_rel = fmaf(fa, g_rel, fb * gt);
            }
            float frac = (float)(sub + 1) / (float)s;
            g_in_buf[47 + i] = g_rel_prev + frac * (g_rel - g_rel_prev);
        }
        vDSP_conv(g_in_buf, 1, w48_rev, 1, gf_buf, 1, n, 48);
        __attribute__((aligned(16))) char bq50[2048];
        lsm_biquad_init(bq50, b0_50, b0_50, 0.0f, a1_50, 0.0f);
        lsm_biquad_process_block(bq50, gf_buf, gs_buf, n);
        for (size_t i=0;i<n;i++){
            float gf = gf_buf[i], gs = gs_buf[i];
            float g_out = (gf < gs && gs > 1e-20f) ? (gf + (gf/gs)*(gf/gs)*(gs - gf)) : gs;
            b[k][0][i] *= g_out;
            b[k][1][i] *= g_out;
            if (use_sat) { b[k][0][i] = sat_f1(b[k][0][i]); b[k][1][i] = sat_f1(b[k][1][i]); }
        }
        free(pk_ring);
    }
    free(g_in_buf); free(gf_buf); free(gs_buf);

    for (int c=0;c<2;c++){
        Bq lp0 = make_xover_bq(0x39306800, +1, 0xbffb42ee, 0x3f76b1f6, 1.0f);
        Bq hp0 = make_xover_bq(0x3f7b4df3, -1, 0xbffb42ee, 0x3f76b1f6, 1.0f);
        Bq lp2 = make_xover_bq(0x3e1e35d2, +1, 0xbf1f7f6a, 0x3e76d4ed, 1.0f);
        Bq hp2 = make_xover_bq(0x3eee9a52, -1, 0xbf1f7f6a, 0x3e76d4ed, 1.0f);
        Bq lp1 = make_xover_bq(0x3b9aad80, +1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq hp1 = make_xover_bq(0x3f6727c9, -1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq ap0 = make_ap_bq(0xbffb42ee, 0x3f76b1f6);
        Bq ap2 = make_ap_bq(0xbf1f7f6a, 0x3e76d4ed);
        bq_process(&lp0, b[0][c], r[0][c], n); bq_process(&hp0, b[1][c], r[1][c], n);
        bq_process(&lp2, b[2][c], r[2][c], n); bq_process(&hp2, b[3][c], r[3][c], n);
        for (size_t i=0;i<n;i++){ s01[c][i]=r[0][c][i]+r[1][c][i]; s23[c][i]=r[2][c][i]+r[3][c][i]; }
        bq_process(&lp1, s01[c], s01[c], n); bq_process(&ap2, s01[c], s01[c], n);
        bq_process(&hp1, s23[c], s23[c], n); bq_process(&ap0, s23[c], s23[c], n);
        for (size_t i=0;i<n;i++) out2[2*i+c] = (s01[c][i] + s23[c][i]) * out_g;
        free(x[c]); free(lo[c]); free(hi[c]); free(s01[c]); free(s23[c]);
        for (int k=0;k<4;k++){ free(b[k][c]); free(r[k][c]); }
    }
}
