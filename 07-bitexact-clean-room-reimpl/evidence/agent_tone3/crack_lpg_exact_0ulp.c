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
    /* Properly settle to steady-state 1.0f with 24576 samples! */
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

    /* Wait: FIRST check what Q and fc give EXACT 0.000000 on g1 (with proper 24576 warmup)!
     * Test fc = 19.95..20.05 (step 0.002), Q = 0.640..0.665 (step 0.0002), BOTH f64 AND f32-cast! */
    for (int f32mode = 0; f32mode <= 1; f32mode++) {
        printf("=== mode=%s (24576-sample settled warmup) fc=19.95..20.05 Q=0.640..0.665 ===\n", f32mode?"f32":"f64");
        double best = 1e9;
        for (int ifc = 19950; ifc <= 20050; ifc += 2) {
            double fc = ifc * 0.001;
            double K = tan(M_PI * fc / 48000.0);
            for (int iq = 6400; iq <= 6650; iq += 2) {
                double Q = iq * 0.0001;
                double d = 1.0 + K/Q + K*K;
                double c[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q+K*K)/d};
                if (f32mode) for (int i = 0; i < 5; i++) c[i] = (double)(float)c[i];
                int s_ulp = (int)llround((1.0 + (double)(float)c[3] + (double)(float)c[4]) * ldexp(1.0, 24));
                if (s_ulp != 114) continue;
                double r8 = sim_vdsp(c, 8, g8, 3072, NULL);
                if (r8 > 0.0008) continue;
                double r4 = sim_vdsp(c, 4, g4, 3072, NULL);
                if (r4 > 0.0008) continue;
                double r1 = sim_vdsp(c, 1, g1, 3072, NULL);
                double tot = r1 + r4 + r8;
                if (tot < best) {
                    best = tot;
                    double m1, m4, m8;
                    sim_vdsp(c, 1, g1, 3072, &m1);
                    sim_vdsp(c, 4, g4, 3072, &m4);
                    sim_vdsp(c, 8, g8, 3072, &m8);
                    printf("  tot=%.7f | fc=%.3f Q=%.4f | r1=%.6f(%.5f) r4=%.6f(%.5f) r8=%.6f(%.5f) | a1=%.9f a2=%.9f b0=%.8e\n",
                           tot, fc, Q, r1, m1, r4, m4, r8, m8, c[3], c[4], c[0]);
                }
            }
        }
    }

    /* Also test exact Tone3 Butterworth / Peaking / RBJ / matched-Z / SVF / Chebyshev / Bessel / Linkwitz formulas at fc = 20.0 Hz! */
    printf("\n=== Exact classic 20.0 Hz formulas (24576 warmup) ===\n");
    double K = tan(M_PI * 20.0 / 48000.0);
    double w0 = 2.0 * M_PI * 20.0 / 48000.0;
    /* Check Q = 0.65, 1/sqrt(2.35), sqrt(2)/2, etc., plus Vicanek LP2, plus bilinear with w0/2 instead of tan(w0/2)! */
    double test_qs[] = {0.6500, 0.6510, 0.6520, 0.6525, 0.6530, 0.6540, 0.6545, 0.6550, 0.6560, 0.6570, 0.6580, 0.6600, 0.70710678};
    for (int i = 0; i < 13; i++) {
        double Q = test_qs[i], d = 1 + K/Q + K*K;
        double c[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q+K*K)/d};
        double r1 = sim_vdsp(c, 1, g1, 3072, NULL);
        double r4 = sim_vdsp(c, 4, g4, 3072, NULL);
        double r8 = sim_vdsp(c, 8, g8, 3072, NULL);
        printf("  BIL_f64 fc=20.0 Q=%.6f (sum=%d): r1=%.6f r4=%.6f r8=%.6f\n",
               Q, (int)llround((1.0+(double)(float)c[3]+(double)(float)c[4])*ldexp(1.0,24)), r1, r4, r8);
    }
    return 0;
}
