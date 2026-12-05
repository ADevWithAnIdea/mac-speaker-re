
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

typedef struct {
    float s1, s2;
    int hold;
} AlcSt;

static inline float alc_step(
    AlcSt *st, float x,
    float a_att, float b_att, float a_rel, float b_rel,
    int H, float th, int mode
) {
    float ax = fabsf(x);
    float s1 = st->s1, s2 = st->s2;
    float s1_old = s1;
    if (ax > s1) {
        if (mode == 0)      s1 = s1 + a_att * (ax - s1);
        else if (mode == 1) s1 = fmaf(a_att, ax - s1, s1);
        else if (mode == 2) s1 = b_att * s1 + a_att * ax;
        else                s1 = fmaf(b_att, s1, a_att * ax);

        int fast2 = (s1_old > s2);
        float a2 = fast2 ? a_att : a_rel;
        float b2 = fast2 ? b_att : b_rel;
        if (mode == 0)      s2 = s2 + a2 * (s1 - s2);
        else if (mode == 1) s2 = fmaf(a2, s1 - s2, s2);
        else if (mode == 2) s2 = b2 * s2 + a2 * s1;
        else                s2 = fmaf(b2, s2, a2 * s1);
        st->hold = H;
    } else {
        if (st->hold > 0) {
            if (ax > th * s1) st->hold = H;
            else st->hold--;
        } else {
            if (mode == 0)      s1 = s1 + a_rel * (ax - s1);
            else if (mode == 1) s1 = fmaf(a_rel, ax - s1, s1);
            else if (mode == 2) s1 = b_rel * s1 + a_rel * ax;
            else                s1 = fmaf(b_rel, s1, a_rel * ax);
        }
        if (mode == 0)      s2 = s2 + a_rel * (s1 - s2);
        else if (mode == 1) s2 = fmaf(a_rel, s1 - s2, s2);
        else if (mode == 2) s2 = b_rel * s2 + a_rel * s1;
        else                s2 = fmaf(b_rel, s2, a_rel * s1);
    }
    st->s1 = s1; st->s2 = s2;
    return s2;
}

/* Full Monitor=3 runner with exact block chunking!
 * nld_mode: 0=tanhf, 1=vvtanhf
 * alc_on: 0 or 1
 * alc_mode: 0=s+a(x-s), 1=fma(a,x-s,s), 2=b*s+a*x, 3=fma(b,s,a*x)
 * div_mode: 0=y/max(e,f) & s*(ei/max(eo,f)), 1=(s*ei)/max(eo,f), 2=y*(1/max(e,f)) & s*(ei*(1/max(eo,f)))
 * z_place: 0=z1_pre+pol_pre + z1_post, 1=both z1_post + pol_pre, 2=pol_post + z1_pre+z1_post
 */
void run_mon3(
    const float *in_interleaved, float *out_mono, size_t n_frames, size_t bs,
    const float *lp48_c, int n_lp48,
    const float *pre_c, int n_pre,
    const float *post_c, int n_post,
    const float *ell_c, int n_ell,
    int pre_pol, int pre_dly, int post_dly,
    int nld_mode, int alc_on, int alc_mode, int div_mode,
    float a_att, float b_att, float a_rel, float b_rel,
    int H, float th, float init_val, float floor_val,
    int pre_alc_order_swap /* 0: pre_pol/pre_dly after pre_c; 1: after hp before lp1 */
) {
    (void)pre_alc_order_swap;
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

    AlcSt st_in = {init_val, init_val, H};
    AlcSt st_out = {init_val, init_val, H};
    int phase = 0;
    float z_pre = 0.0f, z_post = 0.0f;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        for (size_t i = 0; i < m; i++) {
            b48a[i] = 0.5f * (in_interleaved[2*(pos+i)] + in_interleaved[2*(pos+i)+1]);
        }
        cascade_proc(lp48, n_lp48, b48a, b48b, m);

        int n8 = 0;
        int ph0 = phase;
        for (size_t i = 0; i < m; i++) {
            if (phase == 0) b8a[n8++] = b48a[i];
            phase++;
            if (phase == 6) phase = 0;
        }

        if (n8 > 0) {
            if (alc_on) {
                for (int k = 0; k < n8; k++) {
                    float y = b8a[k];
                    float ei = alc_step(&st_in, y, a_att, b_att, a_rel, b_rel, H, th, alc_mode);
                    ei_buf[k] = ei;
                    float d = (ei > floor_val) ? ei : floor_val;
                    float u = (div_mode == 2) ? (y * (1.0f / d)) : (y / d);
                    if (u > 1.2f) u = 1.2f;
                    else if (u < -1.2f) u = -1.2f;
                    b8a[k] = u;
                }
            }
            if (nld_mode == 1) {
                for (int k = 0; k < n8; k++) b8a[k] = 0.8f * b8a[k];
                vvtanhf(b8a, b8a, &n8);
                for (int k = 0; k < n8; k++) b8a[k] = 3.8f * b8a[k];
            } else {
                for (int k = 0; k < n8; k++) b8a[k] = 3.8f * tanhf(0.8f * b8a[k]);
            }

            cascade_proc(pre, n_pre, b8a, b8b, (size_t)n8);
            if (pre_pol < 0) {
                for (int k = 0; k < n8; k++) b8a[k] = -b8a[k];
            }
            if (pre_dly) {
                for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_pre; z_pre = v; }
            }

            if (alc_on) {
                for (int k = 0; k < n8; k++) {
                    float sp = b8a[k];
                    float eo = alc_step(&st_out, sp, a_att, b_att, a_rel, b_rel, H, th, alc_mode);
                    float d = (eo > floor_val) ? eo : floor_val;
                    if (div_mode == 1)      b8a[k] = (sp * ei_buf[k]) / d;
                    else if (div_mode == 2) b8a[k] = sp * (ei_buf[k] * (1.0f / d));
                    else                    b8a[k] = sp * (ei_buf[k] / d);
                }
            }

            cascade_proc(post, n_post, b8a, b8b, (size_t)n8);
            if (post_dly) {
                for (int k = 0; k < n8; k++) { float v = b8a[k]; b8a[k] = z_post; z_post = v; }
            }
        }

        int ph = ph0, idx8 = 0;
        for (size_t i = 0; i < m; i++) {
            if (ph == 0) b48a[i] = 6.0f * b8a[idx8++];
            else b48a[i] = 0.0f;
            ph++;
            if (ph == 6) ph = 0;
        }
        cascade_proc(ell, n_ell, b48a, b48b, m);
        memcpy(out_mono + pos, b48a, m * sizeof(float));
    }

    free(b48a); free(b48b); free(b8a); free(b8b); free(ei_buf);
}
