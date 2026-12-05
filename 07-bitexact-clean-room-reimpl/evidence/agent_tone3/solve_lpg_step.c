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

    /* 1. Direct least-squares fit of (a1, a2, B = b0+b1+b2) to g1[2..2500] where x = 0.25118864315!
     *    y[n] = B*x - a1*y[n-1] - a2*y[n-2]  =>  y[n] - y[n-1] = B*x - (1+a1+a2)*y[n-1] + a2*(y[n-1] - y[n-2])
     *    Wait: even cleaner, fit continuous (fc, Q) to g1[0..2500] using exact f64 simulation first! */
    double xstep = pow(10.0, -12.0 / 20.0);
    double best_e = 1e9, best_fc = 0, best_q = 0;
    for (int ifc = 1900; ifc <= 2150; ifc += 2) {
        double fc = ifc * 0.01;
        double K = tan(M_PI * fc / 48000.0);
        for (int iq = 6000; iq <= 7500; iq += 5) {
            double Q = iq * 0.0001;
            double d = 1.0 + K/Q + K*K;
            double b0 = K*K/d, b1 = 2*b0, b2 = b0, a1 = 2*(K*K-1)/d, a2 = (1-K/Q+K*K)/d;
            double z1 = 1.0 - b0, z2 = b2 - a2, sse = 0;
            for (int k = 0; k < 2500; k++) {
                double y = b0*xstep + z1; z1 = b1*xstep - a1*y + z2; z2 = b2*xstep - a2*y;
                double e = y - g1[k]; sse += e*e;
            }
            if (sse < best_e) { best_e = sse; best_fc = fc; best_q = Q; }
        }
    }
    printf("1. Exact f64 LP2 fit to g1[0..2499]: rmse=%.7f | fc=%.3f Hz, Q=%.5f\n",
           sqrt(best_e / 2500), best_fc, best_q);

    /* Compute implied (a1, a2, b0) of best_fc, best_q! */
    double K = tan(M_PI * best_fc / 48000.0), d = 1.0 + K/best_q + K*K;
    printf("   Implied exact coeffs: b0=%.9e a1=%.9f a2=%.9f | 1+a1+a2=%.9e (%.2f * 2^-24)\n",
           K*K/d, 2*(K*K-1)/d, (1-K/best_q+K*K)/d, 4*K*K/d, (4*K*K/d)*ldexp(1.0, 24));

    /* Check if Q = 0.65..0.67 or 1/sqrt(2) with DIFFERENT filter structure? Wait: check residuals of best_fc, best_q at k=0..2500! */
    {
        double b0 = K*K/d, b1 = 2*b0, b2 = b0, a1 = 2*(K*K-1)/d, a2 = (1-K/best_q+K*K)/d;
        double z1 = 1.0 - b0, z2 = b2 - a2;
        printf("   Residuals (model - oracle) at key k:\n");
        for (int k = 0; k < 2500; k++) {
            double y = b0*xstep + z1; z1 = b1*xstep - a1*y + z2; z2 = b2*xstep - a2*y;
            if (k==0 || k==16 || k==64 || k==256 || k==512 || k==1024 || k==1500 || k==1833 || k==2200)
                printf("     k=%4d: mod=%.7f ora=%.7f err=%+.7f\n", k, y, g1[k], y - g1[k]);
        }
    }

    /* 2. Now run vDSP_biquadm directly on g1, g4, g8 around best_fc, best_q (BOTH f64 AND f32-cast)!! */
    printf("\n2. Native vDSP_biquadm scan on g1, g4, g8 (fc=%.2f..%.2f, Q=%.3f..%.3f):\n",
           best_fc-0.25, best_fc+0.25, best_q-0.02, best_q+0.02);
    double best_v = 1e9;
    for (int f32mode = 0; f32mode <= 1; f32mode++) {
        double bm = 1e9;
        for (int ifc = (int)((best_fc-0.25)*100); ifc <= (int)((best_fc+0.25)*100); ifc += 1) {
            double fc = ifc * 0.01;
            double Kf = tan(M_PI * fc / 48000.0);
            for (int iq = (int)((best_q-0.02)*1000); iq <= (int)((best_q+0.02)*1000); iq += 1) {
                double Qf = iq * 0.001;
                double df = 1.0 + Kf/Qf + Kf*Kf;
                double c[5] = {Kf*Kf/df, 2*Kf*Kf/df, Kf*Kf/df, 2*(Kf*Kf-1)/df, (1-Kf/Qf+Kf*Kf)/df};
                if (f32mode) for (int i = 0; i < 5; i++) c[i] = (double)(float)c[i];
                int s_ulp = (int)llround((1.0 + (double)(float)c[3] + (double)(float)c[4]) * ldexp(1.0, 24));
                if (s_ulp != 114) continue;
                double mx8;
                double r8 = sim_vdsp(c, 8, g8, 3072, &mx8);
                if (r8 < bm) {
                    bm = r8;
                    double mx1, mx4;
                    double r1 = sim_vdsp(c, 1, g1, 3072, &mx1);
                    double r4 = sim_vdsp(c, 4, g4, 3072, &mx4);
                    printf("  mode=%s fc=%.2f Q=%.3f | rmse: bs1=%.6f bs4=%.6f bs8=%.6f (max8=%.6f) | a1=%.9f a2=%.9f b0=%.8e\n",
                           f32mode?"f32":"f64", fc, Qf, r1, r4, r8, mx8, c[3], c[4], c[0]);
                }
            }
        }
    }
    return 0;
}
