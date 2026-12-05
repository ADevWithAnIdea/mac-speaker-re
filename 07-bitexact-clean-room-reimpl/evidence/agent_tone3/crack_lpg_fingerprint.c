/* Crack lp_g to 0 ULP using the exact 8-point (bs=4, bs=8) x (0, -3, -6, -12 dB) DC fingerprint
 * AND the 4096-sample lpg_clean_bs{1,4,8}.txt step response!
 */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { float b0, b1, b2, a1, a2, H[8], C1[8], C2[8]; } FastBq;
static void fastbq_init(FastBq *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0 = b0; q->b1 = b1; q->b2 = b2; q->a1 = a1; q->a2 = a2;
    double bd0 = b0, bd1 = b1, bd2 = b2, ad1 = a1, ad2 = a2, z1 = 0, z2 = 0;
    for (int k = 0; k < 8; k++) {
        double x = (k == 0) ? 1.0 : 0.0;
        double y = bd0*x + z1; z1 = bd1*x - ad1*y + z2; z2 = bd2*x - ad2*y;
        q->H[k] = (float)y;
    }
    z1 = 1; z2 = 0;
    for (int k = 0; k < 8; k++) { double y = z1; z1 = -ad1*y + z2; z2 = -ad2*y; q->C1[k] = (float)y; }
    z1 = 0; z2 = 1;
    for (int k = 0; k < 8; k++) { double y = z1; z1 = -ad1*y + z2; z2 = -ad2*y; q->C2[k] = (float)y; }
}

static float dc_settle(const FastBq *q, int bs, float g) {
    float z1 = g * (1.0f - q->b0), z2 = g * (q->b2 - q->a2);
    float x[8] = {g,g,g,g,g,g,g,g}, y[8];
    int n_it = 24000 / bs;
    for (int it = 0; it < n_it; it++) {
        if (bs == 8) {
            for (int k = 0; k < 4; k++) {
                float acc = q->H[k]*x[0];
                for (int j = 1; j <= k; j++) acc = fmaf(q->H[k-j], x[j], acc);
                y[k] = fmaf(q->C2[k], z2, fmaf(q->C1[k], z1, acc));
            }
            for (int k = 4; k < 8; k++) {
                float A = fmaf(q->C1[k], z1, fmaf(q->H[k-3], x[3], fmaf(q->H[k-2], x[2], fmaf(q->H[k-1], x[1], q->H[k]*x[0]))));
                float B = fmaf(q->C2[k], z2, q->H[k-4]*x[4]);
                for (int j = 5; j <= k; j++) B = fmaf(q->H[k-j], x[j], B);
                y[k] = A + B;
            }
            z1 = fmaf(-q->a1, y[7], fmaf(-q->a2, y[6], fmaf(q->b1, x[7], q->b2*x[6])));
            z2 = fmaf(-q->a2, y[7], q->b2*x[7]);
        } else {
            for (int k = 0; k < 4; k++) {
                float acc = q->H[k]*x[0];
                for (int j = 1; j <= k; j++) acc = fmaf(q->H[k-j], x[j], acc);
                y[k] = fmaf(q->C2[k], z2, fmaf(q->C1[k], z1, acc));
            }
            z1 = fmaf(-q->a1, y[3], fmaf(-q->a2, y[2], fmaf(q->b1, x[3], q->b2*x[2])));
            z2 = fmaf(-q->a2, y[3], q->b2*x[3]);
        }
    }
    return y[bs - 1];
}

int main(void) {
    /* Exact Oracle fingerprint from probe_lut_test.py: */
    const float gs[4]   = { 1.0f, powf(10.0f, -3.0f/20.0f), powf(10.0f, -6.0f/20.0f), powf(10.0f, -12.0f/20.0f) };
    const double t4[4]  = { 1.0040141, 0.7101712, 0.5028938, 0.2521694 };
    const double t8[4]  = { 1.0136606, 0.7135081, 0.5079386, 0.2542073 };

    /* 1. Check Q=0.651, Q=0.642, and best_f32! */
    printf("=== Check existing candidates against 8-point DC fingerprint ===\n");
    double Qs[] = {0.642, 0.650, 0.651, 0.652, 0.654, 0.7071067811865476};
    for (int qi = 0; qi < 6; qi++) {
        double K = tan(M_PI * 20.0 / 48000.0), Q = Qs[qi], d = 1.0 + K/Q + K*K;
        float b0 = (float)(K*K/d), a1 = (float)(2*(K*K-1)/d), a2 = (float)((1 - K/Q + K*K)/d);
        FastBq fb; fastbq_init(&fb, b0, 2*b0, b0, a1, a2);
        double e = 0;
        printf("Q=%.4f: b0=%.8e a1=%.9f a2=%.9f (sum=%.1f*2^-24)\n  ",
               Q, b0, a1, a2, (1.0+a1+a2)*16777216.0);
        for (int j = 0; j < 4; j++) {
            float y4 = dc_settle(&fb, 4, gs[j]), y8 = dc_settle(&fb, 8, gs[j]);
            e += fabs(y4 - t4[j]) + fabs(y8 - t8[j]);
            printf("g%d:(%.6f/%.6f) ", j, y4, y8);
        }
        printf("| err=%.6f\n", e);
    }
    {
        FastBq fb; fastbq_init(&fb, 1.707000024e-6f, 2*1.707000024e-6f, 1.707000024e-6f, -1.995984793f, 0.995991588f);
        double e = 0;
        printf("best_f32:\n  ");
        for (int j = 0; j < 4; j++) {
            float y4 = dc_settle(&fb, 4, gs[j]), y8 = dc_settle(&fb, 8, gs[j]);
            e += fabs(y4 - t4[j]) + fabs(y8 - t8[j]);
            printf("g%d:(%.6f/%.6f) ", j, y4, y8);
        }
        printf("| err=%.6f\n", e);
    }

    /* 2. Scan analytical 2nd-order LPF formulas (bilinear f32/f64, Proakis-Mitra, RBJ f32/f64,
     *    matched-Z, impulse-inv, 2x 1st-order) across fc in [19.0..21.0] x Q in [0.60..0.72]
     *    against the 8-point fingerprint!
     */
    printf("\n=== Scanning fc in [19.5..20.5] x Q in [0.640..0.665] (bilinear f64->f32) ===\n");
    double best_e = 1e9;
    double best_fc = 0, best_Q = 0;
    float bb0=0, ba1=0, ba2=0;
    for (int ifc = 0; ifc <= 200; ifc++) {
        double fc = 19.5 + ifc * 0.005;
        double K = tan(M_PI * fc / 48000.0);
        for (int iq = 0; iq <= 250; iq++) {
            double Q = 0.640 + iq * 0.0001;
            double d = 1.0 + K/Q + K*K;
            float b0 = (float)(K*K/d), a1 = (float)(2*(K*K-1)/d), a2 = (float)((1 - K/Q + K*K)/d);
            /* Quick filter: sum must be 113..115 * 2^-24 */
            double sum = (1.0 + (double)a1 + (double)a2) * 16777216.0;
            if (sum < 112.5 || sum > 115.5) continue;
            FastBq fb; fastbq_init(&fb, b0, 2*b0, b0, a1, a2);
            float y4_0 = dc_settle(&fb, 4, 1.0f);
            if (fabs(y4_0 - t4[0]) > 0.0003) continue;
            float y8_0 = dc_settle(&fb, 8, 1.0f);
            if (fabs(y8_0 - t8[0]) > 0.0003) continue;
            double e = fabs(y4_0 - t4[0]) + fabs(y8_0 - t8[0]);
            for (int j = 1; j < 4; j++) {
                e += fabs(dc_settle(&fb, 4, gs[j]) - t4[j]) + fabs(dc_settle(&fb, 8, gs[j]) - t8[j]);
            }
            if (e < best_e) {
                best_e = e; best_fc = fc; best_Q = Q; bb0 = b0; ba1 = a1; ba2 = a2;
                printf("  HIT fc=%.4f Q=%.5f | b0=%.9e a1=%.9f a2=%.9f (sum=%.0f) | err=%.6f\n",
                       fc, Q, b0, a1, a2, sum, e);
            }
        }
    }
    printf("BEST bilinear: fc=%.4f Q=%.5f err=%.6f | b0=%.9e a1=%.9f a2=%.9f\n",
           best_fc, best_Q, best_e, bb0, ba1, ba2);

    /* 3. Also test Proakis-Mitra float32 (exact same formula as Tone3 Butterworth LP!) across fc=19..21 x sp=0.65..0.85! */
    printf("\n=== Scanning Proakis-Mitra f32 (exact Tone3 design_butterworth formula!) ===\n");
    best_e = 1e9;
    for (int ifc = 0; ifc <= 200; ifc++) {
        float fc = 19.5f + ifc * 0.005f;
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float cw = cosf(w0), sw = sinf(w0);
        for (int isp = 0; isp <= 200; isp++) {
            float sp = 0.70f + isp * 0.0005f; /* damping ratio = 1/(2Q): Q=0.651 -> sp=0.768 */
            float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
            float a1 = -(1.0f + a2) * cw;
            float b0 = ((1.0f + a2) + a1) * 0.25f;
            double sum = (1.0 + (double)a1 + (double)a2) * 16777216.0;
            if (sum < 112.5 || sum > 115.5) continue;
            FastBq fb; fastbq_init(&fb, b0, 2*b0, b0, a1, a2);
            float y4_0 = dc_settle(&fb, 4, 1.0f);
            if (fabs(y4_0 - t4[0]) > 0.0003) continue;
            float y8_0 = dc_settle(&fb, 8, 1.0f);
            if (fabs(y8_0 - t8[0]) > 0.0003) continue;
            double e = fabs(y4_0 - t4[0]) + fabs(y8_0 - t8[0]);
            for (int j = 1; j < 4; j++) {
                e += fabs(dc_settle(&fb, 4, gs[j]) - t4[j]) + fabs(dc_settle(&fb, 8, gs[j]) - t8[j]);
            }
            if (e < best_e) {
                best_e = e;
                printf("  PM HIT fc=%.4f sp=%.5f (Q=%.5f) | b0=%.9e a1=%.9f a2=%.9f (sum=%.0f) | err=%.6f\n",
                       fc, sp, 0.5/sp, b0, a1, a2, sum, e);
            }
        }
    }
    return 0;
}
