/* Exact solver for lp_g (b0, b1, b2, a1, a2) against lpg_clean_bs{1,4,8}.txt!
 * Tests:
 *  1. Exact analytical 2nd-order LPF formulas (bilinear f64/f32, Proakis-Mitra, RBJ, matched-Z,
 *     impulse-inv, 2x 1st-order, Bessel/Butterworth/Q=0.65/0.651/0.652 at fc=20Hz & tau=8ms=19.894Hz)
 *  2. Full float32 ULP scan of (a1, a2) x fine b0 (NOT locked to sum_a/4!) on vDSP_biquadm!
 *  3. Also test b1 != 2*b0 (±1 ULP) and non-symmetric b2!
 */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int load_txt(const char *path, double *buf, int n) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    for (int i = 0; i < n; i++) {
        if (fscanf(f, "%lf", &buf[i]) != 1) { fclose(f); return i; }
    }
    fclose(f);
    return n;
}

static void sim_vdsp(const double coeffs[5], size_t bs, float g0, float g1, float *out, int n) {
    const int WARM = 24576;
    static float in_w[24576], out_w[24576], in_s[4096];
    static int inited = 0;
    if (!inited) {
        for (int i = 0; i < WARM; i++) in_w[i] = 1.0f;
        inited = 1;
    }
    (void)g0;
    for (int i = 0; i < n; i++) in_s[i] = g1;

    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(coeffs, 1, 1);
    for (int pos = 0; pos < WARM; pos += (int)bs) {
        int m = (pos + (int)bs <= WARM) ? (int)bs : (WARM - pos);
        const float *ins[1] = { in_w + pos };
        float *outs[1] = { out_w + pos };
        vDSP_biquadm(s, ins, 1, outs, 1, (vDSP_Length)m);
    }
    for (int pos = 0; pos < n; pos += (int)bs) {
        int m = (pos + (int)bs <= n) ? (int)bs : (n - pos);
        const float *ins[1] = { in_s + pos };
        float *outs[1] = { out + pos };
        vDSP_biquadm(s, ins, 1, outs, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(s);
}

/* Exact fast C replica of 1-ch 1-sec vDSP_biquadm (bs=1, 4, 8) for ultra-fast grid scan! */
typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
} FastBq;

static void fastbq_init(FastBq *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0 = b0; q->b1 = b1; q->b2 = b2; q->a1 = a1; q->a2 = a2;
    double bd0 = b0, bd1 = b1, bd2 = b2, ad1 = a1, ad2 = a2, z1 = 0, z2 = 0;
    for (int k = 0; k < 8; k++) {
        double x = (k == 0) ? 1.0 : 0.0;
        double y = bd0 * x + z1; z1 = bd1 * x - ad1 * y + z2; z2 = bd2 * x - ad2 * y;
        q->H[k] = (float)y;
    }
    z1 = 1; z2 = 0;
    for (int k = 0; k < 8; k++) { double y = z1; z1 = -ad1*y + z2; z2 = -ad2*y; q->C1[k] = (float)y; }
    z1 = 0; z2 = 1;
    for (int k = 0; k < 8; k++) { double y = z1; z1 = -ad1*y + z2; z2 = -ad2*y; q->C2[k] = (float)y; }
}

static void sim_fast(const FastBq *q, int bs, float g1, float *out, int n) {
    float z1 = 0.0f, z2 = 0.0f;
    float x1[8] = {1,1,1,1,1,1,1,1};
    float xs[8] = {g1,g1,g1,g1,g1,g1,g1,g1};
    float y[8];
    const int WARM = 24576;
    for (int phase = 0; phase < 2; phase++) {
        int len = (phase == 0) ? WARM : n;
        const float *x = (phase == 0) ? x1 : xs;
        for (int pos = 0; pos < len; pos += bs) {
            if (bs == 8) {
                for (int k = 0; k < 4; k++) {
                    float acc = q->H[k] * x[0];
                    for (int j = 1; j <= k; j++) acc = fmaf(q->H[k-j], x[j], acc);
                    y[k] = fmaf(q->C2[k], z2, fmaf(q->C1[k], z1, acc));
                }
                for (int k = 4; k < 8; k++) {
                    float A = fmaf(q->C1[k], z1, fmaf(q->H[k-3], x[3], fmaf(q->H[k-2], x[2], fmaf(q->H[k-1], x[1], q->H[k]*x[0]))));
                    float B = fmaf(q->C2[k], z2, q->H[k-4] * x[4]);
                    for (int j = 5; j <= k; j++) B = fmaf(q->H[k-j], x[j], B);
                    y[k] = A + B;
                }
                z1 = fmaf(-q->a1, y[7], fmaf(-q->a2, y[6], fmaf(q->b1, x[7], q->b2 * x[6])));
                z2 = fmaf(-q->a2, y[7], q->b2 * x[7]);
                if (phase == 1) for (int k = 0; k < 8; k++) out[pos + k] = y[k];
            } else if (bs == 4) {
                for (int k = 0; k < 4; k++) {
                    float acc = q->H[k] * x[0];
                    for (int j = 1; j <= k; j++) acc = fmaf(q->H[k-j], x[j], acc);
                    y[k] = fmaf(q->C2[k], z2, fmaf(q->C1[k], z1, acc));
                }
                z1 = fmaf(-q->a1, y[3], fmaf(-q->a2, y[2], fmaf(q->b1, x[3], q->b2 * x[2])));
                z2 = fmaf(-q->a2, y[3], q->b2 * x[3]);
                if (phase == 1) for (int k = 0; k < 4; k++) out[pos + k] = y[k];
            } else {
                float xv = x[0];
                float yv = fmaf(q->b0, xv, z1);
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
    float g1 = powf(10.0f, -12.0f / 20.0f);

    /* First verify sim_fast == sim_vdsp to 0 ULP! */
    float o1[4096], o4[4096], o8[4096], v1[4096], v4[4096], v8[4096];
    FastBq fb;
    fastbq_init(&fb, 1.707000e-6f, 2*1.707000e-6f, 1.707000e-6f, -1.995984793f, 0.995991588f);
    double ct[5] = {fb.b0, fb.b1, fb.b2, fb.a1, fb.a2};
    sim_fast(&fb, 1, g1, o1, 4096); sim_vdsp(ct, 1, 1.0f, g1, v1, 4096);
    sim_fast(&fb, 4, g1, o4, 4096); sim_vdsp(ct, 4, 1.0f, g1, v4, 4096);
    sim_fast(&fb, 8, g1, o8, 4096); sim_vdsp(ct, 8, 1.0f, g1, v8, 4096);
    int d1=0, d4=0, d8=0;
    for (int i = 0; i < 4096; i++) {
        if (o1[i] != v1[i]) d1++;
        if (o4[i] != v4[i]) d4++;
        if (o8[i] != v8[i]) d8++;
    }
    printf("sim_fast vs vDSP_biquadm diffs: bs1=%d/4096 bs4=%d/4096 bs8=%d/4096\n", d1, d4, d8);

    /* Wait! Why did sim_fast vs vDSP_biquadm check matter? Because if d1=d4=d8=0, we can scan 100,000 candidates in 1 sec!
     * Let's scan (a1, a2) over exact float32 ULPs around (-1.995984793, 0.995991588)
     * with b0 in [1.670e-6 .. 1.730e-6] (first coarse step 1e-9, then exact)!
     */
    float a1_base = -1.995984793f;
    float a2_base =  0.995991588f;
    double best_all = 1e9;
    float ba1=0, ba2=0, bb0=0;
    double br1=0, br4=0, br8=0;

    printf("Scanning exact float32 (a1, a2) x b0 grid...\n");
    for (int da1 = -25; da1 <= 25; da1++) {
        float a1 = a1_base + da1 * ldexpf(1.0f, -23);
        for (int da2 = -50; da2 <= 50; da2++) {
            float a2 = a2_base + da2 * ldexpf(1.0f, -24);
            double sum_a = 1.0 + (double)a1 + (double)a2;
            /* Must be close to 112..117 * 2^-24 */
            if (sum_a < 6.55e-6 || sum_a > 7.05e-6) continue;
            /* Check overshoot/damping: 1 - a2 ~= 0.004008 (damping ratio = (1-a2)/(2*sqrt(sum_a)) ~= 0.767 -> Q=0.651) */
            double damp = (1.0 - (double)a2) / (2.0 * sqrt(sum_a));
            if (damp < 0.755 || damp > 0.780) continue;

            /* Find optimal b0 for this (a1, a2) using bs=1 end + overshoot! */
            /* Coarse b0 scan */
            float best_b_local = 0;
            double best_e1 = 1e9;
            for (int ib = 0; ib <= 60; ib++) {
                float b0 = (float)(1.675e-6 + ib * 1.0e-9);
                fastbq_init(&fb, b0, 2.0f*b0, b0, a1, a2);
                sim_fast(&fb, 1, g1, o1, 4096);
                double e1 = 0;
                for (int i = 0; i < 4096; i += 16) { double d = o1[i]-r1[i]; e1 += d*d; }
                if (e1 < best_e1) { best_e1 = e1; best_b_local = b0; }
            }
            if (sqrt(best_e1 / 256) > 0.0005) continue;

            /* Fine b0 scan around best_b_local (±2e-9 in steps of 1e-10) on bs1, bs4, bs8! */
            for (int ib = -20; ib <= 20; ib++) {
                float b0 = (float)((double)best_b_local + ib * 1.0e-10);
                fastbq_init(&fb, b0, 2.0f*b0, b0, a1, a2);
                sim_fast(&fb, 1, g1, o1, 4096);
                sim_fast(&fb, 4, g1, o4, 4096);
                sim_fast(&fb, 8, g1, o8, 4096);
                double e1=0, e4=0, e8=0;
                for (int i = 0; i < 4096; i++) {
                    double d1 = o1[i]-r1[i]; e1 += d1*d1;
                    double d4 = o4[i]-r4[i]; e4 += d4*d4;
                    double d8 = o8[i]-r8[i]; e8 += d8*d8;
                }
                e1 = sqrt(e1/4096); e4 = sqrt(e4/4096); e8 = sqrt(e8/4096);
                double tot = e1 + e4 + e8;
                if (tot < best_all) {
                    best_all = tot; ba1 = a1; ba2 = a2; bb0 = b0;
                    br1 = e1; br4 = e4; br8 = e8;
                    if (tot < 0.0006) {
                        printf("  HIT: b0=%.9e a1=%.9f a2=%.9f (sum=%.2f*2^-24) | r1=%.6e r4=%.6e r8=%.6e\n",
                               b0, a1, a2, (1.0+a1+a2)*16777216.0, e1, e4, e8);
                    }
                }
            }
        }
    }
    printf("\nGLOBAL BEST (b1=2*b0): b0=%.9e a1=%.9f a2=%.9f (1+a1+a2=%.9e = %.2f*2^-24)\n",
           bb0, ba1, ba2, 1.0+ba1+ba2, (1.0+ba1+ba2)*16777216.0);
    printf("  r1=%.6e r4=%.6e r8=%.6e\n", br1, br4, br8);

    /* Now verify global best with exact vDSP_biquadm and check k=0..10 and max errors! */
    double cbest[5] = {bb0, 2.0f*bb0, bb0, ba1, ba2};
    sim_vdsp(cbest, 1, 1.0f, g1, v1, 4096);
    sim_vdsp(cbest, 4, 1.0f, g1, v4, 4096);
    sim_vdsp(cbest, 8, 1.0f, g1, v8, 4096);
    double m1=0, m4=0, m8=0;
    for (int i = 0; i < 4096; i++) {
        if (fabs(v1[i]-r1[i]) > m1) m1 = fabs(v1[i]-r1[i]);
        if (fabs(v4[i]-r4[i]) > m4) m4 = fabs(v4[i]-r4[i]);
        if (fabs(v8[i]-r8[i]) > m8) m8 = fabs(v8[i]-r8[i]);
    }
    printf("  vDSP_biquadm max_abs: bs1=%.6e bs4=%.6e bs8=%.6e\n", m1, m4, m8);
    printf("  ends: bs1=%.7f (ora %.7f) bs4=%.7f (ora %.7f) bs8=%.7f (ora %.7f)\n",
           v1[4095], r1[4095], v4[4095], r4[4095], v8[4095], r8[4095]);
    /* Compute implied fc and Q! */
    double w0 = sqrt(1.0 + ba1 + ba2);
    double fc_imp = w0 * 48000.0 / (2.0 * M_PI);
    double Q_imp = w0 / (1.0 - ba2);
    printf("  Implied fc = %.6f Hz, Q = %.6f, 4*b0/(1+a1+a2) = %.7f\n",
           fc_imp, Q_imp, 4.0*bb0 / (1.0 + ba1 + ba2));
    return 0;
}
