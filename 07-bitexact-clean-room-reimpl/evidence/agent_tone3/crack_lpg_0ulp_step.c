#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double g1[4096], g4[4096], g8[4096];

static void load_txt(const char *path, double *arr) {
    FILE *f = fopen(path, "r");
    for (int i = 0; i < 4096; i++) fscanf(f, "%lf", &arr[i]);
    fclose(f);
}

static double sim_vdsp(const double c[5], int bs, const double *ref, int n_chk, double *out_mx) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[512], out[512];
    const float *ins[1] = {in}; float *outs[1] = {out};
    for (int i = 0; i < bs; i++) in[i] = 1.0f;
    for (int b = 0; b < 4096 / bs; b++) vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
    float target = powf(10.0f, -12.0f / 20.0f);
    for (int i = 0; i < bs; i++) in[i] = target;
    double sse = 0, mx = 0;
    for (int pos = 0; pos < n_chk; pos += bs) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        for (int k = 0; k < bs; k++) {
            double e = fabs((double)out[k] - ref[pos + k]);
            sse += e * e;
            if (e > mx) mx = e;
        }
    }
    vDSP_biquadm_DestroySetup(st);
    if (out_mx) *out_mx = mx;
    return sqrt(sse / n_chk);
}

int main(void) {
    load_txt("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/lpg_clean_bs1.txt", g1);
    load_txt("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/lpg_clean_bs4.txt", g4);
    load_txt("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/lpg_clean_bs8.txt", g8);

    /* Fine scan BOTH f64 and f32-cast over fc = 19.95..20.05 (step 0.002), Q = 0.648..0.657 (step 0.0001) on g1+g4+g8! */
    for (int f32mode = 0; f32mode <= 1; f32mode++) {
        printf("=== mode=%s fine scan fc=19.95..20.05 Q=0.648..0.657 ===\n", f32mode?"f32":"f64");
        double best = 1e9;
        for (int ifc = 19950; ifc <= 20050; ifc += 2) {
            double fc = ifc * 0.001;
            double K = tan(M_PI * fc / 48000.0);
            for (int iq = 6480; iq <= 6570; iq += 1) {
                double Q = iq * 0.0001;
                double d = 1.0 + K/Q + K*K;
                double c[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q+K*K)/d};
                if (f32mode) for (int i = 0; i < 5; i++) c[i] = (double)(float)c[i];
                int s_ulp = (int)llround((1.0 + (double)(float)c[3] + (double)(float)c[4]) * ldexp(1.0, 24));
                if (s_ulp != 114) continue;
                double r1 = sim_vdsp(c, 1, g1, 3072, NULL);
                if (r1 > 0.0018) continue;
                double r4 = sim_vdsp(c, 4, g4, 3072, NULL);
                double r8 = sim_vdsp(c, 8, g8, 3072, NULL);
                double tot = r1 + r4 + r8;
                if (tot < best) {
                    best = tot;
                    double m1, m4, m8;
                    sim_vdsp(c, 1, g1, 3072, &m1);
                    sim_vdsp(c, 4, g4, 3072, &m4);
                    sim_vdsp(c, 8, g8, 3072, &m8);
                    printf("  tot=%.6f | fc=%.3f Q=%.4f | r1=%.6f(%.5f) r4=%.6f(%.5f) r8=%.6f(%.5f) | a1=%.9f a2=%.9f b0=%.8e\n",
                           tot, fc, Q, r1, m1, r4, m4, r8, m8, c[3], c[4], c[0]);
                }
            }
        }
    }

    /* ALSO scan EVERY float32 a1 in [-1.99605, -1.99592] (1-ULP!) directly on g1 (bs=1 ONLY depends on f32 b0, a1, a2!) */
    printf("\n=== Direct 1-ULP bs=1 step-response scan a1 in [-1.99605, -1.99592] ===\n");
    float a1_0 = -1.996050f;
    uint32_t u0; memcpy(&u0, &a1_0, 4);
    double best1 = 1e9;
    for (int da = 0; da < 1100; da++) {
        uint32_t u = u0 - (uint32_t)da;
        float a1; memcpy(&a1, &u, 4);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        for (int ib = -10; ib <= 10; ib++) {
            float b0 = 1.710e-6f * (1.0f + ib * 0.0005f);
            double c[5] = {b0, 2.0f*b0, b0, a1, a2};
            double m1;
            double r1 = sim_vdsp(c, 1, g1, 3072, &m1);
            if (r1 < best1) {
                best1 = r1;
                double m4, m8;
                double r4 = sim_vdsp(c, 4, g4, 3072, &m4);
                double r8 = sim_vdsp(c, 8, g8, 3072, &m8);
                printf("  bs1=%.6f(%.5f) bs4=%.6f(%.5f) bs8=%.6f(%.5f) | a1=%.9f a2=%.9f b0=%.8e\n",
                       r1, m1, r4, m4, r8, m8, a1, a2, b0);
            }
        }
    }
    return 0;
}
