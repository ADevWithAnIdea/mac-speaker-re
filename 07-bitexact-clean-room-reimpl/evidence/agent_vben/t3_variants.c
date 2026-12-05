
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

#pragma STDC FP_CONTRACT OFF

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float s1, s2;
} Bq;

static void init_bq(Bq *q, float b0, float b1, float b2, float a1, float a2, int f32_tbl) {
    q->b0 = b0; q->b1 = b1; q->b2 = b2; q->a1 = a1; q->a2 = a2;
    q->s1 = 0.0f; q->s2 = 0.0f;
    if (!f32_tbl) {
        double db0=b0, db1=b1, db2=b2, da1=a1, da2=a2;
        double h[8], c1[8], c2[8];
        h[0] = db0;
        h[1] = db1 - da1 * h[0];
        for (int k = 2; k < 8; k++) h[k] = (k == 2 ? db2 : 0.0) - da1 * h[k-1] - da2 * h[k-2];
        c1[0] = 1.0; c1[1] = -da1;
        for (int k = 2; k < 8; k++) c1[k] = -da1 * c1[k-1] - da2 * c1[k-2];
        c2[0] = 0.0; c2[1] = 1.0;
        for (int k = 2; k < 8; k++) c2[k] = -da1 * c2[k-1] - da2 * c2[k-2];
        for (int k = 0; k < 8; k++) { q->H[k] = (float)h[k]; q->C1[k] = (float)c1[k]; q->C2[k] = (float)c2[k]; }
    } else {
        float h[8], c1[8], c2[8];
        h[0] = b0;
        h[1] = b1 - a1 * h[0];
        for (int k = 2; k < 8; k++) h[k] = (k == 2 ? b2 : 0.0f) - a1 * h[k-1] - a2 * h[k-2];
        c1[0] = 1.0f; c1[1] = -a1;
        for (int k = 2; k < 8; k++) c1[k] = -a1 * c1[k-1] - a2 * c1[k-2];
        c2[0] = 0.0f; c2[1] = 1.0f;
        for (int k = 2; k < 8; k++) c2[k] = -a1 * c2[k-1] - a2 * c2[k-2];
        for (int k = 0; k < 8; k++) { q->H[k] = h[k]; q->C1[k] = c1[k]; q->C2[k] = c2[k]; }
    }
}

static inline float mac(float a, float b, float c, int use_fma) {
    return use_fma ? fmaf(a, b, c) : (a * b + c);
}

static void proc_bq(Bq *q, const float *x, float *y, size_t n, int use_fma) {
    const float b0 = q->b0, b1 = q->b1, b2 = q->b2, a1 = q->a1, a2 = q->a2;
    const float *H = q->H, *C1 = q->C1, *C2 = q->C2;
    float z1 = q->s1, z2 = q->s2;
    size_t i = 0;
    while (i + 8 <= n) {
        const float *xb = x + i; float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = mac(H[k - j], xb[j], acc, use_fma);
            acc = mac(C1[k], z1, acc, use_fma);
            acc = mac(C2[k], z2, acc, use_fma);
            yb[k] = acc;
        }
        for (int k = 4; k < 8; k++) {
            float A = H[k] * xb[0];
            A = mac(H[k - 1], xb[1], A, use_fma);
            A = mac(H[k - 2], xb[2], A, use_fma);
            A = mac(H[k - 3], xb[3], A, use_fma);
            A = mac(C1[k], z1, A, use_fma);
            float B = H[k - 4] * xb[4];
            B = mac(C2[k], z2, B, use_fma);
            if (k >= 5) B = mac(H[k - 5], xb[5], B, use_fma);
            if (k >= 6) B = mac(H[k - 6], xb[6], B, use_fma);
            if (k >= 7) B = mac(H[k - 7], xb[7], B, use_fma);
            yb[k] = A + B;
        }
        z1 = mac(-a1, yb[7], mac(-a2, yb[6], mac(b1, xb[7], b2 * xb[6], use_fma), use_fma), use_fma);
        z2 = mac(-a2, yb[7], b2 * xb[7], use_fma);
        i += 8;
    }
    while (i + 4 <= n) {
        const float *xb = x + i; float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) acc = mac(H[k - j], xb[j], acc, use_fma);
            acc = mac(C1[k], z1, acc, use_fma);
            acc = mac(C2[k], z2, acc, use_fma);
            yb[k] = acc;
        }
        z1 = mac(-a1, yb[3], mac(-a2, yb[2], mac(b1, xb[3], b2 * xb[2], use_fma), use_fma), use_fma);
        z2 = mac(-a2, yb[3], b2 * xb[3], use_fma);
        i += 4;
    }
    while (i < n) {
        float xi = x[i];
        float out = mac(b0, xi, z1, use_fma);
        z1 = mac(-a1, out, mac(b1, xi, z2, use_fma), use_fma);
        z2 = mac(b2, xi, -a2 * out, use_fma);
        y[i] = out;
        i++;
    }
    q->s1 = z1; q->s2 = z2;
}

void run_cascade(
    const float *coeffs, size_t nsec,
    const float *in, float *out, size_t n, size_t bs,
    int use_fma, int f32_tbl
) {
    Bq *qs = (Bq *)calloc(nsec, sizeof(Bq));
    for (size_t s = 0; s < nsec; s++)
        init_bq(&qs[s], coeffs[5*s], coeffs[5*s+1], coeffs[5*s+2], coeffs[5*s+3], coeffs[5*s+4], f32_tbl);
    float *tmp_a = (float *)malloc(bs * sizeof(float));
    float *tmp_b = (float *)malloc(bs * sizeof(float));
    for (size_t pos = 0; pos < n; pos += bs) {
        size_t m = (pos + bs <= n) ? bs : (n - pos);
        for (size_t k = 0; k < m; k++) tmp_a[k] = in[pos + k];
        for (size_t s = 0; s < nsec; s++) {
            proc_bq(&qs[s], tmp_a, tmp_b, m, use_fma);
            float *sw = tmp_a; tmp_a = tmp_b; tmp_b = sw;
        }
        for (size_t k = 0; k < m; k++) out[pos + k] = tmp_a[k];
    }
    free(tmp_a); free(tmp_b);
    free(qs);
}
