
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} LsmBq;

static void bq_init(LsmBq *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0 = b0; bq->b1 = b1; bq->b2 = b2; bq->a1 = a1; bq->a2 = a2;
    bq->z1 = 0.0f; bq->z2 = 0.0f;
    double hd[8], C1d[8], C2d[8], z1d = 0.0, z2d = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b1 * xi - (double)a1 * out + z2d;
        z2d = (double)b2 * xi - (double)a2 * out;
        hd[i] = out;
    }
    C1d[0] = 1.0; C1d[1] = -(double)a1;
    C2d[0] = 0.0; C2d[1] = 1.0;
    for (int i = 2; i < 8; i++) {
        C1d[i] = -(double)a1 * C1d[i - 1] - (double)a2 * C1d[i - 2];
        C2d[i] = -(double)a1 * C2d[i - 1] - (double)a2 * C2d[i - 2];
    }
    for (int i = 0; i < 8; i++) {
        bq->H[i] = (float)hd[i]; bq->C1[i] = (float)C1d[i]; bq->C2[i] = (float)C2d[i];
    }
}

static void bq_proc(LsmBq *bq, const float *x, float *y, size_t n) {
    const float b0 = bq->b0, b1 = bq->b1, b2 = bq->b2, a1 = bq->a1, a2 = bq->a2;
    const float *H = bq->H, *C1 = bq->C1, *C2 = bq->C2;
    float z1 = bq->z1, z2 = bq->z2;
    size_t i = 0;
    while (i + 8 <= n) {
        const float *xb = x + i; float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        for (int k = 4; k < 8; k++) {
            float A = H[k] * xb[0];
            A = fmaf(H[k - 1], xb[1], A);
            A = fmaf(H[k - 2], xb[2], A);
            A = fmaf(H[k - 3], xb[3], A);
            A = fmaf(C1[k], z1, A);
            float B = H[k - 4] * xb[4];
            B = fmaf(C2[k], z2, B);
            if (k >= 5) B = fmaf(H[k - 5], xb[5], B);
            if (k >= 6) B = fmaf(H[k - 6], xb[6], B);
            if (k >= 7) B = fmaf(H[k - 7], xb[7], B);
            yb[k] = A + B;
        }
        z1 = fmaf(-a1, yb[7], fmaf(-a2, yb[6], fmaf(b1, xb[7], b2 * xb[6])));
        z2 = fmaf(-a2, yb[7], b2 * xb[7]);
        i += 8;
    }
    while (i + 4 <= n) {
        const float *xb = x + i; float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = fmaf(H[k - j], xb[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2 * xb[2])));
        z2 = fmaf(-a2, yb[3], b2 * xb[3]);
        i += 4;
    }
    while (i < n) {
        float xi = x[i];
        float out = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * out);
        y[i] = out;
        i++;
    }
    bq->z1 = z1; bq->z2 = z2;
}

static void cascade_proc(LsmBq *bqs, int nsec, float *a, float *b, size_t n) {
    float *src = a, *dst = b;
    for (int s = 0; s < nsec; s++) {
        bq_proc(&bqs[s], src, dst, n);
        float *t = src; src = dst; dst = t;
    }
    if (src != a) memcpy(a, src, n * sizeof(float));
}

/* Formula modes:
 * 0: s + a*(x - s)
 * 1: fmaf(a, x - s, s)
 * 2: b*s + a*x
 * 3: fmaf(b, s, a*x)
 * 4: fmaf(a, x, b*s)
 * 5: x + b*(s - x)
 * 6: fmaf(b, s - x, x)
 * 7: x - b*(x - s)
 * 8: double precision! (s + a*(x - s) in double)
 * 9: double precision with b*s + a*x
 * 10: s1_f32, but check (ax >= s1) instead of (ax > s1)
 * 11: s1_f32, check (s1_old >= s2) instead of (s1_old > s2)
 * 12: s1_f32, BOTH >=
 * 13: What if s1 = x (instant peak!) when ax > s1? (no, already ruled out by k_att sweep)
 */
static inline float upd_f32(float s, float x, float a, float b, int fmode) {
    switch (fmode) {
        case 0: return s + a * (x - s);
        case 1: return fmaf(a, x - s, s);
        case 2: return b * s + a * x;
        case 3: return fmaf(b, s, a * x);
        case 4: return fmaf(a, x, b * s);
        case 5: return x + b * (s - x);
        case 6: return fmaf(b, s - x, x);
        case 7: return x - b * (x - s);
        default: return s + a * (x - s);
    }
}

typedef struct { float s1, s2; double d1, d2; int hold; } AlcSt;

static inline float alc_step(
    AlcSt *st, float x,
    float a_att, float b_att, float a_rel, float b_rel,
    double da_att, double db_att, double da_rel, double db_rel,
    int H, float th, int fmode, int cmp_ge
) {
    if (fmode == 8 || fmode == 9) {
        double ax = fabs((double)x);
        double s1 = st->d1, s2 = st->d2;
        double s1_old = s1;
        if (cmp_ge ? (ax >= s1) : (ax > s1)) {
            s1 = (fmode == 8) ? (s1 + da_att * (ax - s1)) : (db_att * s1 + da_att * ax);
            int f2 = cmp_ge ? (s1_old >= s2) : (s1_old > s2);
            double a2 = f2 ? da_att : da_rel, b2 = f2 ? db_att : db_rel;
            s2 = (fmode == 8) ? (s2 + a2 * (s1 - s2)) : (b2 * s2 + a2 * s1);
            st->hold = H;
        } else {
            if (st->hold > 0) {
                if (ax > (double)th * s1) st->hold = H;
                else st->hold--;
            } else {
                s1 = (fmode == 8) ? (s1 + da_rel * (ax - s1)) : (db_rel * s1 + da_rel * ax);
            }
            s2 = (fmode == 8) ? (s2 + da_rel * (s1 - s2)) : (db_rel * s2 + da_rel * s1);
        }
        st->d1 = s1; st->d2 = s2;
        return (float)s2;
    }

    float ax = fabsf(x);
    float s1 = st->s1, s2 = st->s2;
    float s1_old = s1;
    int att = (cmp_ge & 1) ? (ax >= s1) : (ax > s1);
    if (att) {
        s1 = upd_f32(s1, ax, a_att, b_att, fmode);
        int f2 = (cmp_ge & 2) ? (s1_old >= s2) : (s1_old > s2);
        s2 = upd_f32(s2, s1, f2 ? a_att : a_rel, f2 ? b_att : b_rel, fmode);
        st->hold = H;
    } else {
        if (st->hold > 0) {
            if ((cmp_ge & 4) ? (ax >= th * s1) : (ax > th * s1)) st->hold = H;
            else st->hold--;
        } else {
            s1 = upd_f32(s1, ax, a_rel, b_rel, fmode);
        }
        s2 = upd_f32(s2, s1, a_rel, b_rel, fmode);
    }
    st->s1 = s1; st->s2 = s2;
    return s2;
}

void run_crack(
    const float *in_interleaved, float *out_mono, size_t n_frames, size_t bs,
    const float *lp48_c, int n_lp48,
    const float *pre_c, int n_pre,
    const float *post_c, int n_post,
    const float *ell_c, int n_ell,
    int pre_pol, int pre_dly, int post_dly,
    float a_att, float b_att, float a_rel, float b_rel,
    double da_att, double db_att, double da_rel, double db_rel,
    int H, float th, float init_val, float floor_val,
    int fmode, int cmp_ge, int div_mode
) {
    LsmBq lp48[16], pre[16], post[16], ell[8];
    for (int i = 0; i < n_lp48; i++) bq_init(&lp48[i], lp48_c[5*i], lp48_c[5*i+1], lp48_c[5*i+2], lp48_c[5*i+3], lp48_c[5*i+4]);
    for (int i = 0; i < n_pre; i++)  bq_init(&pre[i],  pre_c[5*i],  pre_c[5*i+1],  pre_c[5*i+2],  pre_c[5*i+3],  pre_c[5*i+4]);
    for (int i = 0; i < n_post; i++) bq_init(&post[i], post_c[5*i], post_c[5*i+1], post_c[5*i+2], post_c[5*i+3], post_c[5*i+4]);
    for (int i = 0; i < n_ell; i++)  bq_init(&ell[i],  ell_c[5*i],  ell_c[5*i+1],  ell_c[5*i+2],  ell_c[5*i+3],  ell_c[5*i+4]);

    float *b48a = (float *)malloc(bs * sizeof(float));
    float *b48b = (float *)malloc(bs * sizeof(float));
    size_t max8 = bs / 6 + 4;
    float *b8a = (float *)malloc(max8 * sizeof(float));
    float *b8b = (float *)malloc(max8 * sizeof(float));
    float *ei_buf = (float *)malloc(max8 * sizeof(float));

    AlcSt st_in  = {init_val, init_val, (double)init_val, (double)init_val, H};
    AlcSt st_out = {init_val, init_val, (double)init_val, (double)init_val, H};
    int phase = 0;
    float z_pre = 0.0f, z_post = 0.0f;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        for (size_t i = 0; i < m; i++)
            b48a[i] = 0.5f * (in_interleaved[2*(pos+i)] + in_interleaved[2*(pos+i)+1]);
        cascade_proc(lp48, n_lp48, b48a, b48b, m);

        int n8 = 0, ph0 = phase;
        for (size_t i = 0; i < m; i++) {
            if (phase == 0) b8a[n8++] = b48a[i];
            if (++phase == 6) phase = 0;
        }
        if (n8 > 0) {
            for (int k = 0; k < n8; k++) {
                float y = b8a[k];
                float ei = alc_step(&st_in, y, a_att, b_att, a_rel, b_rel, da_att, db_att, da_rel, db_rel, H, th, fmode, cmp_ge);
                ei_buf[k] = ei;
                float d = (ei > floor_val) ? ei : floor_val;
                float u = (div_mode == 2) ? (y * (1.0f / d)) : (y / d);
                if (u > 1.2f) u = 1.2f;
                else if (u < -1.2f) u = -1.2f;
                b8a[k] = 0.8f * u;
            }
            vvtanhf(b8a, b8a, &n8);
            for (int k = 0; k < n8; k++) b8a[k] = 3.8f * b8a[k];

            cascade_proc(pre, n_pre, b8a, b8b, (size_t)n8);
            if (pre_pol < 0) for (int k = 0; k < n8; k++) b8a[k] = -b8a[k];
            if (pre_dly) for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_pre; z_pre = v; }

            for (int k = 0; k < n8; k++) {
                float sp = b8a[k];
                float eo = alc_step(&st_out, sp, a_att, b_att, a_rel, b_rel, da_att, db_att, da_rel, db_rel, H, th, fmode, cmp_ge);
                float d = (eo > floor_val) ? eo : floor_val;
                b8a[k] = (div_mode == 2) ? (sp * (ei_buf[k] * (1.0f / d))) : (sp * (ei_buf[k] / d));
            }
            cascade_proc(post, n_post, b8a, b8b, (size_t)n8);
            if (post_dly) for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_post; z_post = v; }
        }
        int ph = ph0, idx8 = 0;
        for (size_t i = 0; i < m; i++) {
            b48a[i] = (ph == 0) ? (6.0f * b8a[idx8++]) : 0.0f;
            if (++ph == 6) ph = 0;
        }
        cascade_proc(ell, n_ell, b48a, b48b, m);
        memcpy(out_mono + pos, b48a, m * sizeof(float));
    }
    free(b48a); free(b48b); free(b8a); free(b8b); free(ei_buf);
}
