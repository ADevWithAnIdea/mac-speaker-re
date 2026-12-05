#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double g1[4096], g4[4096], g8[4096];
static void load_txt(const char *path, double *arr) { FILE *f=fopen(path,"r"); for(int i=0;i<4096;i++) fscanf(f,"%lf",&arr[i]); fclose(f); }

static double sim_vdsp(const double c[5], int bs, const double *ref, int n_chk, double *out_mx) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16]; const float *ins[1] = {in}; float *outs[1] = {out};
    for (int i = 0; i < bs; i++) in[i] = 1.0f;
    for (int b = 0; b < 24576 / bs; b++) vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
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

    /* 1. Ultra-fine 1-ULP scan of f32 a1 in [-1.996010, -1.995965] (~380 ULPs) with sum = 114*2^-24,
     *    scanning b0 in [1.703e-6, 1.716e-6] in 65 fine steps (2e-10 step = 1.5 ULP!) */
    printf("=== 1. Fine f32 (a1, a2, b0) scan around a1=-1.995988 (24576 warmup!) ===\n");
    float a1_hi = -1.996010f;
    uint32_t u0; memcpy(&u0, &a1_hi, 4);
    double best = 1e9;
    for (int da = 0; da < 380; da++) {
        uint32_t u = u0 - (uint32_t)da;
        float a1; memcpy(&a1, &u, 4);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2) - 114.0 * ldexp(1.0, -24)) > 1e-12) continue;
        /* First quick check on bs=1 with nominal b0 = 1.708e-6 */
        double cn[5] = {1.708e-6, 3.416e-6, 1.708e-6, a1, a2};
        if (sim_vdsp(cn, 1, g1, 2048, NULL) > 0.0030) continue;
        for (int ib = 0; ib <= 65; ib++) {
            float b0 = (float)(1.703e-6 + ib * 2.0e-10);
            double c[5] = {b0, 2.0f*b0, b0, a1, a2};
            double r8 = sim_vdsp(c, 8, g8, 3072, NULL);
            if (r8 > 0.0005) continue;
            double r4 = sim_vdsp(c, 4, g4, 3072, NULL);
            if (r4 > 0.0005) continue;
            double r1 = sim_vdsp(c, 1, g1, 3072, NULL);
            double tot = r1 + r4 + r8;
            if (tot < best) {
                best = tot;
                double m1, m4, m8;
                sim_vdsp(c, 1, g1, 3072, &m1);
                sim_vdsp(c, 4, g4, 3072, &m4);
                sim_vdsp(c, 8, g8, 3072, &m8);
                printf("  F32 tot=%.7f | r1=%.6f(%.5f) r4=%.6f(%.5f) r8=%.6f(%.5f) | a1=%.9f a2=%.9f b0=%.9e\n",
                       tot, r1, m1, r4, m4, r8, m8, a1, a2, b0);
            }
        }
    }

    /* 2. Check exact f64 (fc=19.970..20.010 step 0.001, Q=0.6500..0.6550 step 0.0001) on g1+g4+g8! */
    printf("\n=== 2. Ultra-fine f64 (fc, Q) scan on g1+g4+g8 ===\n");
    double best64 = 1e9;
    for (int ifc = 19970; ifc <= 20010; ifc++) {
        double fc = ifc * 0.001;
        double K = tan(M_PI * fc / 48000.0);
        for (int iq = 6500; iq <= 6550; iq++) {
            double Q = iq * 0.0001;
            double d = 1.0 + K/Q + K*K;
            double c[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q+K*K)/d};
            int s_ulp = (int)llround((1.0 + (double)(float)c[3] + (double)(float)c[4]) * ldexp(1.0, 24));
            if (s_ulp != 114) continue;
            double r8 = sim_vdsp(c, 8, g8, 3072, NULL);
            if (r8 > 0.0004) continue;
            double r4 = sim_vdsp(c, 4, g4, 3072, NULL);
            if (r4 > 0.0004) continue;
            double r1 = sim_vdsp(c, 1, g1, 3072, NULL);
            double tot = r1 + r4 + r8;
            if (tot < best64) {
                best64 = tot;
                double m1, m4, m8;
                sim_vdsp(c, 1, g1, 3072, &m1);
                sim_vdsp(c, 4, g4, 3072, &m4);
                sim_vdsp(c, 8, g8, 3072, &m8);
                printf("  F64 tot=%.7f | fc=%.3f Q=%.4f | r1=%.6f(%.5f) r4=%.6f(%.5f) r8=%.6f(%.5f) | a1=%.9f a2=%.9f b0=%.9e\n",
                       tot, fc, Q, r1, m1, r4, m4, r8, m8, c[3], c[4], c[0]);
            }
        }
    }
    printf("Done (best_f32=%.7f, best_f64=%.7f)\n", best, best64);
    return 0;
}
