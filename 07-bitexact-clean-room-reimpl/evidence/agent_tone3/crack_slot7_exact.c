#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int test_4ch(const double *secs, int nsec, const float *ref) {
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
    float in0[512] = {0}, in2[512] = {0}, out0[512], out2[512];
    in2[0] = 1.0f;
    const float *ins[4] = {in0, in0, in2, in0};
    float *outs[4] = {out0, out0, out2, out0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
    int diffs = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &out2[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) diffs++;
    }
    return diffs;
}

static float step_ulp(float x, int d) {
    while (d > 0) { x = nextafterf(x, 1e30f); d--; }
    while (d < 0) { x = nextafterf(x, -1e30f); d++; }
    return x;
}

int main(void) {
    float ref7[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/t3_slot7_ref.f32", "rb");
    fread(ref7, 4, 512, f); fclose(f);

    /* 1. Try SINGLE 1st-order section [b0, b1, 0, a1, 0]!
     *    b0 = ref7[0], a1 = -ref7[2]/ref7[1], b1 = ref7[1] + a1*b0 */
    float b0_1 = ref7[0];
    double a1_est = -(double)ref7[2] / (double)ref7[1];
    float a1_1 = (float)a1_est;
    float b1_1 = (float)((double)ref7[1] + a1_est * (double)b0_1);
    printf("1-sec est: b0=%.9g b1=%.9g a1=%.9g\n", b0_1, b1_1, a1_1);
    int best1 = 999;
    float bb0=0, bb1=0, ba1=0;
    for (int d0 = -2; d0 <= 2; d0++)
        for (int d1 = -6; d1 <= 6; d1++)
            for (int da = -6; da <= 6; da++) {
                float cb0 = step_ulp(b0_1, d0), cb1 = step_ulp(b1_1, d1), ca1 = step_ulp(a1_1, da);
                double sec[5] = {cb0, cb1, 0.0, ca1, 0.0};
                int d = test_4ch(sec, 1, ref7);
                if (d < best1) { best1 = d; bb0 = cb0; bb1 = cb1; ba1 = ca1; }
            }
    printf("1-sec best: diffs=%d/512  b0=%.9g b1=%.9g a1=%.9g\n", best1, bb0, bb1, ba1);

    /* 2. Check our current 2-sec (split_n1=1) and test with ±ulp search on sec0/sec1! */
    const double PId = 3.14159265358979323846;
    double f0 = 1539.9212646484375, f1 = 1026.6142578125, g = 1.3668289184570312;
    double wc = tan(PId * sqrt(f0 * f1) / 48000.0);
    double G = pow(10.0, g / 20.0), A = sqrt(G);
    double d0 = 1.0/A + wc, d1 = 1.0 + wc;
    double s2[10] = {
        (1.0+wc)/d0, (wc-1.0)/d0, 0.0, (wc-1.0/A)/d0, 0.0,
        (A+wc)/d1,   (wc-A)/d1,   0.0, (wc-1.0)/d1,   0.0
    };
    printf("2-sec exact double: diffs=%d/512\n", test_4ch(s2, 2, ref7));
    double s2_rev[10] = {
        s2[5], s2[6], 0.0, s2[8], 0.0,
        s2[0], s2[1], 0.0, s2[3], 0.0
    };
    printf("2-sec reversed:     diffs=%d/512\n", test_4ch(s2_rev, 2, ref7));
    /* Single 1st-order shelf exact double: H(s) = (A*s + wc) / (s/A + wc) = G*(s + wc/A) / (s + wc*A) */
    double d_1 = 1.0 + wc * A;
    double s1_dbl[5] = {
        G*(1.0 + wc/A)/d_1, G*(wc/A - 1.0)/d_1, 0.0, (wc*A - 1.0)/d_1, 0.0
    };
    printf("1-sec exact double: diffs=%d/512  [%.9g, %.9g, 0, %.9g, 0]\n",
           test_4ch(s1_dbl, 1, ref7), s1_dbl[0], s1_dbl[1], s1_dbl[3]);
    /* Check if ref7 has ANY tiny b2/a2 (2nd-order section!) by checking h[k]/h[k-1] for k=1..20! */
    for (int k = 1; k <= 12; k++) {
        printf("  ref7[%2d]/ref7[%2d] = %.10f\n", k+1, k, (double)ref7[k+1]/(double)ref7[k]);
    }
    return 0;
}
