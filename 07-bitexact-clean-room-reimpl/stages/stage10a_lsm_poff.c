/*
 * Clean-room bit-exact (0 ULP) C kernel for 10a_LSM (Protection = off).
 *
 * Implements the 3-tier vectorized Transposed Direct Form II (TDF-II) biquad
 * (8-wide -> 4-wide -> scalar tail) with precomputed float32(float64) impulse
 * response H[0..7] and zero-input state transition C1[0..7], C2[0..7] tables,
 * plus the 352-sample delay line and -0.0 -> +0.0 canonicalization across all
 * 4 output channels (ch0/ch1 = woofer L/R biquad + delay, ch2/ch3 = tweeter L/R delay).
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8];
    float C1[8];
    float C2[8];
    float z1, z2;
} LsmBiquad;

void lsm_biquad_init(LsmBiquad *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0 = b0;
    bq->b1 = b1;
    bq->b2 = b2;
    bq->a1 = a1;
    bq->a2 = a2;
    bq->z1 = 0.0f;
    bq->z2 = 0.0f;

    double hd[8], C1d[8], C2d[8];
    double z1d = 0.0, z2d = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b1 * xi - (double)a1 * out + z2d;
        z2d = (double)b2 * xi - (double)a2 * out;
        hd[i] = out;
    }
    C1d[0] = 1.0;
    C1d[1] = -(double)a1;
    C2d[0] = 0.0;
    C2d[1] = 1.0;
    for (int i = 2; i < 8; i++) {
        C1d[i] = -(double)a1 * C1d[i - 1] - (double)a2 * C1d[i - 2];
        C2d[i] = -(double)a1 * C2d[i - 1] - (double)a2 * C2d[i - 2];
    }
    for (int i = 0; i < 8; i++) {
        bq->H[i]  = (float)hd[i];
        bq->C1[i] = (float)C1d[i];
        bq->C2[i] = (float)C2d[i];
    }
}

void lsm_biquad_reset(LsmBiquad *bq) {
    bq->z1 = 0.0f;
    bq->z2 = 0.0f;
}

void lsm_biquad_process_block(LsmBiquad *bq, const float *x, float *y, size_t n) {
    const float b0 = bq->b0, b1 = bq->b1, b2 = bq->b2, a1 = bq->a1, a2 = bq->a2;
    const float *H = bq->H, *C1 = bq->C1, *C2 = bq->C2;
    float z1 = bq->z1, z2 = bq->z2;
    size_t i = 0;

    /* 8-wide tier */
    while (i + 8 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        /* Lanes 0..3: sequential FMA x0..xk, then C1*z1, then C2*z2 */
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) {
                acc = fmaf(H[k - j], xb[j], acc);
            }
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        /* Lanes 4..7: 2-accumulator split A={x0..x3, z1}, B={x4, z2, x5..xk}, y = A + B */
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

    /* 4-wide tier */
    while (i + 4 <= n) {
        const float *xb = x + i;
        float *yb = y + i;
        for (int k = 0; k < 4; k++) {
            float acc = H[k] * xb[0];
            for (int j = 1; j <= k; j++) {
                acc = fmaf(H[k - j], xb[j], acc);
            }
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            yb[k] = acc;
        }
        z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2 * xb[2])));
        z2 = fmaf(-a2, yb[3], b2 * xb[3]);
        i += 4;
    }

    /* Scalar tail */
    while (i < n) {
        const float xi = x[i];
        const float out = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * out);
        y[i] = out;
        i++;
    }

    bq->z1 = z1;
    bq->z2 = z2;
}

typedef struct {
    LsmBiquad bq_ch[2];
    int use_comp[2];
    size_t delay_len;
    size_t delay_pos;
    float *delay_buf; /* 4 * delay_len */
} LsmPoffState;

LsmPoffState *lsm_poff_create(
    float b0_L, float b1_L, float b2_L, float a1_L, float a2_L, int use_comp_L,
    float b0_R, float b1_R, float b2_R, float a1_R, float a2_R, int use_comp_R,
    size_t delay_len
) {
    LsmPoffState *st = (LsmPoffState *)calloc(1, sizeof(LsmPoffState));
    if (!st) return NULL;
    lsm_biquad_init(&st->bq_ch[0], b0_L, b1_L, b2_L, a1_L, a2_L);
    lsm_biquad_init(&st->bq_ch[1], b0_R, b1_R, b2_R, a1_R, a2_R);
    st->use_comp[0] = use_comp_L;
    st->use_comp[1] = use_comp_R;
    st->delay_len = delay_len;
    st->delay_pos = 0;
    if (delay_len > 0) {
        st->delay_buf = (float *)calloc(4 * delay_len, sizeof(float));
        if (!st->delay_buf) {
            free(st);
            return NULL;
        }
    }
    return st;
}

void lsm_poff_reset(LsmPoffState *st) {
    if (!st) return;
    lsm_biquad_reset(&st->bq_ch[0]);
    lsm_biquad_reset(&st->bq_ch[1]);
    st->delay_pos = 0;
    if (st->delay_buf && st->delay_len > 0) {
        memset(st->delay_buf, 0, 4 * st->delay_len * sizeof(float));
    }
}

void lsm_poff_destroy(LsmPoffState *st) {
    if (!st) return;
    free(st->delay_buf);
    free(st);
}

void lsm_poff_process_interleaved(
    LsmPoffState *st,
    const float *in2,
    float *out4,
    size_t n_frames,
    size_t block_size
) {
    if (!st || n_frames == 0) return;
    if (block_size == 0) block_size = n_frames;

    float *xL = (float *)malloc(block_size * sizeof(float));
    float *xR = (float *)malloc(block_size * sizeof(float));
    float *yL = (float *)malloc(block_size * sizeof(float));
    float *yR = (float *)malloc(block_size * sizeof(float));
    if (!xL || !xR || !yL || !yR) {
        free(xL); free(xR); free(yL); free(yR);
        return;
    }

    const size_t dlen = st->delay_len;
    size_t dpos = st->delay_pos;
    float *dbuf = st->delay_buf;

    for (size_t pos = 0; pos < n_frames; pos += block_size) {
        const size_t n = (pos + block_size <= n_frames) ? block_size : (n_frames - pos);
        for (size_t i = 0; i < n; i++) {
            xL[i] = in2[(pos + i) * 2 + 0];
            xR[i] = in2[(pos + i) * 2 + 1];
        }

        if (st->use_comp[0]) {
            lsm_biquad_process_block(&st->bq_ch[0], xL, yL, n);
        } else {
            memcpy(yL, xL, n * sizeof(float));
        }

        if (st->use_comp[1]) {
            lsm_biquad_process_block(&st->bq_ch[1], xR, yR, n);
        } else {
            memcpy(yR, xR, n * sizeof(float));
        }

        if (dlen > 0) {
            for (size_t i = 0; i < n; i++) {
                const size_t base = dpos * 4;
                const float o0 = dbuf[base + 0];
                const float o1 = dbuf[base + 1];
                const float o2 = dbuf[base + 2];
                const float o3 = dbuf[base + 3];

                dbuf[base + 0] = yL[i];
                dbuf[base + 1] = yR[i];
                dbuf[base + 2] = xL[i];
                dbuf[base + 3] = xR[i];

                dpos++;
                if (dpos == dlen) dpos = 0;

                const size_t ob = (pos + i) * 4;
                /* +0.0f canonicalizes -0.0f to +0.0f matching all 4 LSM output channels */
                out4[ob + 0] = o0 + 0.0f;
                out4[ob + 1] = o1 + 0.0f;
                out4[ob + 2] = o2 + 0.0f;
                out4[ob + 3] = o3 + 0.0f;
            }
        } else {
            for (size_t i = 0; i < n; i++) {
                const size_t ob = (pos + i) * 4;
                out4[ob + 0] = yL[i] + 0.0f;
                out4[ob + 1] = yR[i] + 0.0f;
                out4[ob + 2] = xL[i] + 0.0f;
                out4[ob + 3] = xR[i] + 0.0f;
            }
        }
    }

    st->delay_pos = dpos;
    free(xL);
    free(xR);
    free(yL);
    free(yR);
}
