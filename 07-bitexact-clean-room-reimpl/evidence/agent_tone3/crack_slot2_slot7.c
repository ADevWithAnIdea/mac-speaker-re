#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int test_bqm_2sec(const double c[10], const float *ref) {
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c, 2, 1);
    float in[512] = {0}, out[512] = {0}; in[0] = 1.0f;
    const float *ins[1] = {in}; float *outs[1] = {out};
    vDSP_biquadm(s, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(s);
    int diffs = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &out[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) diffs++;
    }
    return diffs;
}

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    float ref2[512], ref7[512];
    char p2[256], p7[256];
    snprintf(p2,256,"%s/t3_slot2_ref.f32",dir); snprintf(p7,256,"%s/t3_slot7_ref.f32",dir);
    FILE *f2=fopen(p2,"rb"), *f7=fopen(p7,"rb");
    fread(ref2,4,512,f2); fread(ref7,4,512,f7); fclose(f2); fclose(f7);

    // === 1. Slot 2 (LP4 @ 2495.068603515625 Hz): test exact f32/f64 formulas + FMA/noFMA + cot/tan! ===
    float f0_2 = 2495.068603515625f;
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    double K_d = tan(PId * (double)f0_2 / 48000.0);
    double c0_d = 2.0 * sin(PId / 8.0), c1_d = 2.0 * sin(3.0 * PId / 8.0);
    float s0_a1 = (float)(2.0*(K_d*K_d - 1.0)/(1.0 + c0_d*K_d + K_d*K_d));
    float s0_a2 = (float)((1.0 - c0_d*K_d + K_d*K_d)/(1.0 + c0_d*K_d + K_d*K_d));
    float s1_a1 = (float)(2.0*(K_d*K_d - 1.0)/(1.0 + c1_d*K_d + K_d*K_d));
    float s1_a2 = (float)((1.0 - c1_d*K_d + K_d*K_d)/(1.0 + c1_d*K_d + K_d*K_d));

    // Verify exact ULP offset of Slot 2's 2 sections by searching +-2 ULP around s0_a1, s0_a2, s1_a1, s1_a2!
    printf("=== Slot 2 exact 0/512 coeff ULP offsets ===\n");
    for (int d0a1=-1; d0a1<=1; d0a1++)
    for (int d0a2=-2; d0a2<=2; d0a2++)
    for (int d1a1=-1; d1a1<=1; d1a1++)
    for (int d1a2=-1; d1a2<=1; d1a2++) {
        float a1_0 = u2f(f2u(s0_a1) + d0a1), a2_0 = u2f(f2u(s0_a2) + d0a2);
        float a1_1 = u2f(f2u(s1_a1) + d1a1), a2_1 = u2f(f2u(s1_a2) + d1a2);
        float b0_0 = ((1.0f + a2_0) + a1_0) * 0.25f;
        float b0_1 = ((1.0f + a2_1) + a1_1) * 0.25f;
        double c[10] = { b0_0, 2*b0_0, b0_0, a1_0, a2_0, b0_1, 2*b0_1, b0_1, a1_1, a2_1 };
        int df = test_bqm_2sec(c, ref2);
        if (df == 0) {
            printf("  SLOT 2 EXACT 0/512! d=(%d,%d,%d,%d) | s0=(a1=%.9g a2=%.9g) s1=(a1=%.9g a2=%.9g)\n",
                   d0a1, d0a2, d1a1, d1a2, a1_0, a2_0, a1_1, a2_1);
        }
    }

    // === 2. Slot 7 (HighShelf +1.367 dB, f_a=1539.92, f_b=1026.61, 2x 1st-order sections!) ===
    // Extract exact ULP offsets of Slot 7's 6 nonzero float32 coeffs!
    // Wait: let's read exact Slot 7 params: g=1.366666..., f0=1539.92..., f1=1026.61...
    // First compute our current double values:
    float g7 = 1.3666666746139526f, fa7 = 1539.9200439453125f, fb7 = 1026.61328125f;
    // Wait: check exact values from our previous printout:
    // our sec0: b0=1.07515317 b1=-0.911311522 a1=-0.836158354
    // our sec1: b0=1.07562192 b1=-0.923232795 a1=-0.847610879
    // Note: in vDSP_biquadm, a 2-section 1st-order cascade has total transfer function:
    //   H(z) = (B0 + B1*z^-1 + B2*z^-2) / (1 + A1*z^-1 + A2*z^-2)
    // We can solve (A1, A2, B0, B1, B2) from ref7[0..4] to full float32 precision and factor into the 2 real roots!
    double h[8]; for (int i=0;i<8;i++) h[i] = ref7[i];
    double det = h[2]*h[2] - h[1]*h[3];
    double A1 = -(h[3]*h[2] - h[4]*h[1]) / det;
    double A2 = -(h[2]*h[4] - h[3]*h[3]) / det;
    double B0 = h[0], B1 = h[1] + A1*h[0], B2 = h[2] + A1*h[1] + A2*h[0];
    double discA = sqrt(A1*A1 - 4*A2);
    double p0 = 0.5*(A1 + discA), p1 = 0.5*(A1 - discA); // wait: (1 + a1_0 z^-1)(1 + a1_1 z^-1) => a1_0 + a1_1 = A1, a1_0*a1_1 = A2
    double discB = sqrt(B1*B1 - 4*B0*B2);
    double r0 = 0.5*(B1 + discB)/B0, r1 = 0.5*(B1 - discB)/B0; // (1 + r0 z^-1)(1 + r1 z^-1)
    printf("\n=== Slot 7 exact factored roots from ref7[0..4] ===\n");
    printf("  poles (a1): %.9g, %.9g\n", p0, p1);
    printf("  zeros (b1/b0): %.9g, %.9g, B0_prod=%.9g\n", r0, r1, B0);
    // Test exact +-3 ULP search on Slot 7's 2 sections (knowing DC gain of each section = 1.0 => b0 + b1 = 1 + a1!)
    // WAIT A SECOND!! CHECK DC GAIN OF EACH SECTION OF SLOT 7!!
    // sec0: (b0 + b1) / (1 + a1) = (1.07515317 - 0.911311522)/(1 - 0.836158354) = 0.16384165 / 0.16384165 == 1.0000000!!
    // sec1: (b0 + b1) / (1 + a1) = (1.07562192 - 0.923232795)/(1 - 0.847610879) = 0.15238913 / 0.15238912 == 1.0000000!!
    float q0_a1 = (float)p0, q1_a1 = (float)p1; // p0 ~ -0.836158, p1 ~ -0.847611
    // Try both orderings (p0, p1) with (r0, r1): note sec0 has zero at wc (r1 = -0.847611 == p1!!), sec1 has pole at wc (p1)!
    printf("  Notice: p1 = %.9g vs r0 = %.9g (POLE-ZERO CANCELLATION AT wc!!)\n", p1, r0);
    // Compute our exact float32 starting guess for sec0 and sec1:
    float s0b0 = 1.07515317f, s0b1 = -0.911311522f, s0a1 = -0.836158354f;
    float s1b0 = 1.07562192f, s1b1 = -0.923232795f, s1a1 = -0.847610879f;
    // Search +-3 ULP on (s0a1, s1a1, s0b0, s1b0) with b1 = (1 + a1) - b0 (or +-2 ULP on b1)!
    int found7 = 0;
    for (int da0=-3; da0<=3 && !found7; da0++)
    for (int da1=-3; da1<=3 && !found7; da1++)
    for (int db0=-3; db0<=3 && !found7; db0++)
    for (int db1=-3; db1<=3 && !found7; db1++) {
        float a0 = u2f(f2u(s0a1)+da0), a1 = u2f(f2u(s1a1)+da1);
        float b0 = u2f(f2u(s0b0)+db0), b1 = u2f(f2u(s1b0)+db1);
        float c0 = (1.0f + a0) - b0, c1 = (1.0f + a1) - b1;
        for (int dc0=-1; dc0<=1; dc0++)
        for (int dc1=-1; dc1<=1; dc1++) {
            float bb0 = u2f(f2u(c0)+dc0), bb1 = u2f(f2u(c1)+dc1);
            double cc[10] = { b0, bb0, 0, a0, 0, b1, bb1, 0, a1, 0 };
            int df = test_bqm_2sec(cc, ref7);
            if (df == 0) {
                printf("  SLOT 7 EXACT 0/512! sec0=(%.9g, %.9g, %.9g) sec1=(%.9g, %.9g, %.9g)\n",
                       b0, bb0, a0, b1, bb1, a1);
                printf("    ULP vs our dbl: da0=%d da1=%d db0=%d db1=%d dc0=%d dc1=%d\n", da0, da1, db0, db1, dc0, dc1);
                found7 = 1;
            }
        }
    }
    if (!found7) printf("  Slot 7 not found in +-3 ULP (check exact params from JSON!)\n");
    return 0;
}
