/* Wide exact float32 ULP scan for lp_g (a1, a2) x b0 using ultra-fast 8-point DC fingerprint
 * + exact verification against 4096-sample lpg_clean_bs{1,4,8}.txt!
 */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int load_txt(const char *path, double *buf, int n) {
    FILE *f = fopen(path, "r"); if (!f) return 0;
    for (int i = 0; i < n; i++) if (fscanf(f, "%lf", &buf[i]) != 1) { fclose(f); return i; }
    fclose(f); return n;
}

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
    int n_it = 16000 / bs;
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

static void sim_step(const FastBq *q, int bs, float g1, float *out, int n) {
    float z1 = 0, z2 = 0, x1[8] = {1,1,1,1,1,1,1,1}, xs[8] = {g1,g1,g1,g1,g1,g1,g1,g1}, y[8];
    for (int phase = 0; phase < 2; phase++) {
        int len = (phase == 0) ? 24576 : n;
        const float *x = (phase == 0) ? x1 : xs;
        for (int pos = 0; pos < len; pos += bs) {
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
                if (phase == 1) for (int k = 0; k < 8; k++) out[pos+k] = y[k];
            } else if (bs == 4) {
                for (int k = 0; k < 4; k++) {
                    float acc = q->H[k]*x[0];
                    for (int j = 1; j <= k; j++) acc = fmaf(q->H[k-j], x[j], acc);
                    y[k] = fmaf(q->C2[k], z2, fmaf(q->C1[k], z1, acc));
                }
                z1 = fmaf(-q->a1, y[3], fmaf(-q->a2, y[2], fmaf(q->b1, x[3], q->b2*x[2])));
                z2 = fmaf(-q->a2, y[3], q->b2*x[3]);
                if (phase == 1) for (int k = 0; k < 4; k++) out[pos+k] = y[k];
            } else {
                float xv = x[0], yv = fmaf(q->b0, xv, z1);
                z1 = fmaf(-q->a1, yv, fmaf(q->b1, xv, z2));
                z2 = fmaf(q->b2, xv, -q->a2 * yv);
                if (phase == 1) out[pos] = yv;
            }
        }
    }
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char p1[512], p4[512], p8[512];
    snprintf(p1, sizeof(p1), "%s/lpg_clean_bs1.txt", dir);
    snprintf(p4, sizeof(p4), "%s/lpg_clean_bs4.txt", dir);
    snprintf(p8, sizeof(p8), "%s/lpg_clean_bs8.txt", dir);
    double r1[4096], r4[4096], r8[4096];
    load_txt(p1, r1, 4096); load_txt(p4, r4, 4096); load_txt(p8, r8, 4096);

    const float gs[4]  = { 1.0f, powf(10.0f, -3.0f/20.0f), powf(10.0f, -6.0f/20.0f), powf(10.0f, -12.0f/20.0f) };
    const double t4[4] = { 1.0040141, 0.7101712, 0.5028938, 0.2521694 };
    const double t8[4] = { 1.0136606, 0.7135081, 0.5079386, 0.2542073 };

    /* Note: for fixed a1, a2 with 1+a1+a2 = 114*2^-24 (or 113..115),
     * a1 + a2 = -1 + k * 2^-24!
     * Near a1 = -1.995985, 1 ULP of a1 = 2^-23 = 2 * 2^-24, so a2 is determined by (a1, k)!
     * Wait: scan ALL a1 in [-1.99630 .. -1.99570] (step 2^-23 -> ~5000 values!) x k in {113, 114, 115}!
     * For each (a1, a2), scan b0 in [1.68e-6 .. 1.74e-6] (first 1e-9 steps -> 60 vals, only when sum=114 and damp in [0.75..0.78]!).
     */
    printf("Scanning ALL float32 (a1, a2) with sum in {113,114,115}*2^-24 & Q in [0.640..0.665]...\n");
    float a1_lo = -1.996100f, a1_hi = -1.995880f;
    float o1[4096], o4[4096], o8[4096];
    double best_step = 1e9;
    int hits = 0;

    for (float a1 = a1_lo; a1 <= a1_hi; a1 += ldexpf(1.0f, -23)) {
        for (int ksum = 113; ksum <= 115; ksum++) {
            float a2 = (float)(-1.0 - (double)a1 + ksum * ldexp(1.0, -24));
            if (fabs((1.0 + (double)a1 + (double)a2) * 16777216.0 - ksum) > 0.01) continue;
            double sum_a = 1.0 + (double)a1 + (double)a2;
            double Q = sqrt(sum_a) / (1.0 - (double)a2);
            if (Q < 0.645 || Q > 0.660) continue;

            /* Coarse b0 scan with dc_settle at g=1.0, bs=4 and bs=8 (super fast!) */
            for (int ib = 0; ib <= 50; ib++) {
                float b0 = (float)(1.685e-6 + ib * 1.0e-9);
                FastBq fb; fastbq_init(&fb, b0, 2.0f*b0, b0, a1, a2);
                float y4_0 = dc_settle(&fb, 4, 1.0f);
                if (fabs(y4_0 - t4[0]) > 0.00025) continue;
                float y8_0 = dc_settle(&fb, 8, 1.0f);
                if (fabs(y8_0 - t8[0]) > 0.00025) continue;
                double e8p = fabs(y4_0 - t4[0]) + fabs(y8_0 - t8[0]);
                for (int j = 1; j < 4; j++) {
                    e8p += fabs(dc_settle(&fb, 4, gs[j]) - t4[j]) + fabs(dc_settle(&fb, 8, gs[j]) - t8[j]);
                }
                if (e8p < 0.0020) {
                    /* Fine b0 refinement & full step response check! */
                    for (int fb_i = -10; fb_i <= 10; fb_i++) {
                        float b0f = (float)((double)b0 + fb_i * 1.0e-10);
                        FastBq fbf; fastbq_init(&fbf, b0f, 2.0f*b0f, b0f, a1, a2);
                        double ef = 0;
                        for (int j = 0; j < 4; j++) {
                            ef += fabs(dc_settle(&fbf, 4, gs[j]) - t4[j]) + fabs(dc_settle(&fbf, 8, gs[j]) - t8[j]);
                        }
                        if (ef < 0.0012) {
                            sim_step(&fbf, 1, gs[3], o1, 4096);
                            sim_step(&fbf, 4, gs[3], o4, 4096);
                            sim_step(&fbf, 8, gs[3], o8, 4096);
                            double s1=0, s4=0, s8=0;
                            for (int i = 0; i < 4096; i++) {
                                double d1 = o1[i]-r1[i]; s1 += d1*d1;
                                double d4 = o4[i]-r4[i]; s4 += d4*d4;
                                double d8 = o8[i]-r8[i]; s8 += d8*d8;
                            }
                            s1 = sqrt(s1/4096); s4 = sqrt(s4/4096); s8 = sqrt(s8/4096);
                            double tot = s1 + s4 + s8;
                            if (tot < best_step) {
                                best_step = tot;
                                hits++;
                                printf("  BEST#%d: b0=%.9e a1=%.9f a2=%.9f (k=%d Q=%.5f) | dc8=%.6f | r1=%.6e r4=%.6e r8=%.6e\n",
                                       hits, b0f, a1, a2, ksum, Q, ef, s1, s4, s8);
                            }
                        }
                    }
                }
            }
        }
    }
    printf("Done. Total improvements: %d, best_tot=%.6e\n", hits, best_step);
    return 0;
}
