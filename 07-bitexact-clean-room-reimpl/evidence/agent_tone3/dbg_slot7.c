#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

static void run4(const double *secs, int nsec, float out2[512]) {
    double c4[16 * 20];
    for (int s = 0; s < nsec; s++) {
        for (int ch = 0; ch < 4; ch++) {
            int base = s * 20 + ch * 5;
            if (ch == 2) {
                for (int j = 0; j < 5; j++) c4[base + j] = secs[s*5 + j];
            } else {
                c4[base + 0] = 1.0;
                for (int j = 1; j < 5; j++) c4[base + j] = 0.0;
            }
        }
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)nsec, 4);
    float in0[512] = {0}, in2[512] = {0}, out0[512];
    in2[0] = 1.0f;
    const float *ins[4] = {in0, in0, in2, in0};
    float *outs[4] = {out0, out0, out2, out0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
}

int main(void) {
    float ref7[512], out[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/t3_slot7_ref.f32", "rb");
    fread(ref7, 4, 512, f); fclose(f);

    /* Wait: try 1-sec with EXACT b0, b1, a1! */
    const double PId = 3.14159265358979323846;
    double f0 = 1539.9212646484375, f1 = 1026.6142578125, g = 1.3668289184570312;
    double wc = tan(PId * sqrt(f0 * f1) / 48000.0);
    double G = pow(10.0, g / 20.0), A = sqrt(G);
    double d_1 = 1.0 + wc * A;
    double s1[5] = { G*(1.0 + wc/A)/d_1, G*(wc/A - 1.0)/d_1, 0.0, (wc*A - 1.0)/d_1, 0.0 };
    run4(s1, 1, out);
    printf("=== 1-sec exact double ===\n");
    for (int i = 0; i < 15; i++)
        printf("  %2d: ref=%+.9g  out=%+.9g  diff=%+.3e  ulp=%+d\n", i, ref7[i], out[i], out[i]-ref7[i], ulpd(out[i], ref7[i]));

    /* WAIT A SECOND! Check if ref7[k] has a TINY second-order term or pole!
       Fit a1 to ref7[1..60] via least squares: ref7[k] = -a1 * ref7[k-1] */
    double num = 0, den = 0;
    for (int k = 2; k < 60; k++) { num += (double)ref7[k] * ref7[k-1]; den += (double)ref7[k-1] * ref7[k-1]; }
    double p_fit = num / den;
    printf("\nFitted single pole p = %.10f (vs exact %.10f, diff=%.3e)\n", p_fit, (1.0 - wc*A)/(1.0 + wc*A), p_fit - (1.0 - wc*A)/(1.0 + wc*A));
    double b1_fit = (double)ref7[1] - p_fit * (double)ref7[0];
    printf("Implied b0=%.10f  b1=%.10f  b0+b1=%.10f  1-p=%.10f  DC=(b0+b1)/(1-p)=%.10f\n",
           (double)ref7[0], b1_fit, (double)ref7[0]+b1_fit, 1.0-p_fit, ((double)ref7[0]+b1_fit)/(1.0-p_fit));
    /* Test 1-sec with fitted p_fit! */
    double s1f[5] = { (double)ref7[0], b1_fit, 0.0, -p_fit, 0.0 };
    run4(s1f, 1, out);
    int d = 0;
    for (int i = 0; i < 512; i++) if (ulpd(out[i], ref7[i]) != 0) d++;
    printf("1-sec with fitted p: diffs=%d/512\n", d);
    for (int i = 0; i < 15; i++)
        printf("  %2d: ref=%+.9g  out=%+.9g  ulp=%+d\n", i, ref7[i], out[i], ulpd(out[i], ref7[i]));

    /* Now try 1-sec search around fitted p_fit (wider ±20 ULP!) */
    float b0f = ref7[0], b1f = (float)b1_fit, a1f = (float)(-p_fit);
    int best = 999; float bb0=0, bb1=0, ba1=0;
    for (int db0 = -2; db0 <= 2; db0++) {
        float cb0 = b0f; for (int t=0;t<abs(db0);t++) cb0 = nextafterf(cb0, db0>0?1e30f:-1e30f);
        for (int db1 = -20; db1 <= 20; db1++) {
            float cb1 = b1f; for (int t=0;t<abs(db1);t++) cb1 = nextafterf(cb1, db1>0?1e30f:-1e30f);
            for (int da1 = -20; da1 <= 20; da1++) {
                float ca1 = a1f; for (int t=0;t<abs(da1);t++) ca1 = nextafterf(ca1, da1>0?1e30f:-1e30f);
                double sec[5] = {cb0, cb1, 0.0, ca1, 0.0};
                run4(sec, 1, out);
                int dd = 0;
                for (int i = 0; i < 512; i++) if (ulpd(out[i], ref7[i]) != 0) dd++;
                if (dd < best) { best = dd; bb0 = cb0; bb1 = cb1; ba1 = ca1; }
            }
        }
    }
    printf("Wider 1-sec search best: diffs=%d/512  b0=%.9g b1=%.9g a1=%.9g\n", best, bb0, bb1, ba1);
    return 0;
}
