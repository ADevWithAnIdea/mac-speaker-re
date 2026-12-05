#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int test_bqm4(const double *c1, int nsec, const float *ref) {
    double c4[20 * 4];
    for (int s = 0; s < nsec; s++) {
        for (int ch = 0; ch < 4; ch++) {
            for (int k = 0; k < 5; k++) c4[s*20 + ch*5 + k] = c1[s*5 + k];
        }
    }
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c4, nsec, 4);
    float in[4][512] = {{0}}, out[4][512] = {{0}};
    for (int ch=0;ch<4;ch++) in[ch][0] = 1.0f;
    const float *ins[4] = {in[0], in[1], in[2], in[3]};
    float *outs[4] = {out[0], out[1], out[2], out[3]};
    vDSP_biquadm(s, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(s);
    int diffs = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &out[0][i], 4); memcpy(&ub, &ref[i], 4);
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
    for (int i=0;i<512;i++) ref2[i] = -ref2[i];

    // 1. Slot 2 (LP4 @ 2495.068603515625 Hz)
    float f0_2 = 2495.068603515625f;
    const double PId = 3.14159265358979323846;
    double K_d = tan(PId * (double)f0_2 / 48000.0);
    double c0_d = 2.0 * sin(PId / 8.0), c1_d = 2.0 * sin(3.0 * PId / 8.0);
    float s0_a1 = (float)(2.0*(K_d*K_d - 1.0)/(1.0 + c0_d*K_d + K_d*K_d));
    float s0_a2 = (float)((1.0 - c0_d*K_d + K_d*K_d)/(1.0 + c0_d*K_d + K_d*K_d));
    float s1_a1 = (float)(2.0*(K_d*K_d - 1.0)/(1.0 + c1_d*K_d + K_d*K_d));
    float s1_a2 = (float)((1.0 - c1_d*K_d + K_d*K_d)/(1.0 + c1_d*K_d + K_d*K_d));
    float s0_b0 = ((1.0f + s0_a2) + s0_a1) * 0.25f;
    float s1_b0 = ((1.0f + s1_a2) + s1_a1) * 0.25f;
    printf("=== 1. Slot 2 (4ch vDSP_biquadm) ===\n");
    for (int d0a1=-1; d0a1<=1; d0a1++)
    for (int d0a2=-2; d0a2<=2; d0a2++)
    for (int d1a1=-1; d1a1<=1; d1a1++)
    for (int d1a2=-1; d1a2<=1; d1a2++) {
        float a1_0 = u2f(f2u(s0_a1)+d0a1), a2_0 = u2f(f2u(s0_a2)+d0a2);
        float a1_1 = u2f(f2u(s1_a1)+d1a1), a2_1 = u2f(f2u(s1_a2)+d1a2);
        float b0 = ((1.0f + a2_0) + a1_0) * 0.25f;
        float b1 = ((1.0f + a2_1) + a1_1) * 0.25f;
        double c[10] = {b0, 2*b0, b0, a1_0, a2_0, b1, 2*b1, b1, a1_1, a2_1};
        int df = test_bqm4(c, 2, ref2);
        if (df == 0) {
            printf("  SLOT 2 EXACT 0/512! da0=(%d,%d) da1=(%d,%d) | s0=(b0=%.9g a1=%.9g a2=%.9g) s1=(b0=%.9g a1=%.9g a2=%.9g)\n",
                   d0a1, d0a2, d1a1, d1a2, b0, a1_0, a2_0, b1, a1_1, a2_1);
        }
    }

    // 2. Slot 7 (HighShelf, 1-sec AND 2-sec!)
    printf("\n=== 2. Slot 7 (4ch vDSP_biquadm) ===\n");
    double b0_7d = ref7[0], a1_7d = -(double)ref7[2] / (double)ref7[1], b1_7d = (double)ref7[1] + a1_7d * b0_7d;
    float b0_7 = (float)b0_7d, b1_7 = (float)b1_7d, a1_7 = (float)a1_7d;
    int best1 = 999;
    for (int db0=-2; db0<=2; db0++)
    for (int db1=-2; db1<=2; db1++)
    for (int da1=-2; da1<=2; da1++) {
        float bb0=u2f(f2u(b0_7)+db0), bb1=u2f(f2u(b1_7)+db1), aa1=u2f(f2u(a1_7)+da1);
        double c[5] = { bb0, bb1, 0, aa1, 0 };
        int df = test_bqm4(c, 1, ref7);
        if (df < best1) best1 = df;
        if (df == 0) printf("  SLOT 7 1-SEC EXACT 0/512! b0=%.9g b1=%.9g a1=%.9g\n", bb0, bb1, aa1);
    }
    printf("  Slot 7 best 1-sec diffs = %d\n", best1);

    // Also test 2-sec Slot 7 (our split_n1=1)!
    float s0b0 = 1.07515317f, s0b1 = -0.911311522f, s0a1 = -0.836158354f;
    float s1b0 = 1.07562192f, s1b1 = -0.923232795f, s1a1 = -0.847610879f;
    int best2 = 999;
    for (int da0=-2; da0<=2; da0++)
    for (int da1=-2; da1<=2; da1++)
    for (int db0=-2; db0<=2; db0++)
    for (int db1=-2; db1<=2; db1++) {
        float a0 = u2f(f2u(s0a1)+da0), a1 = u2f(f2u(s1a1)+da1);
        float b0 = u2f(f2u(s0b0)+db0), b1 = u2f(f2u(s1b0)+db1);
        float c0 = (1.0f + a0) - b0, c1 = (1.0f + a1) - b1;
        for (int dc0=-1; dc0<=1; dc0++)
        for (int dc1=-1; dc1<=1; dc1++) {
            float bb0 = u2f(f2u(c0)+dc0), bb1 = u2f(f2u(c1)+dc1);
            double cc[10] = { b0, bb0, 0, a0, 0, b1, bb1, 0, a1, 0 };
            int df = test_bqm4(cc, 2, ref7);
            if (df < best2) best2 = df;
            if (df == 0) {
                printf("  SLOT 7 2-SEC EXACT 0/512! da=(%d,%d) db=(%d,%d) dc=(%d,%d)\n", da0, da1, db0, db1, dc0, dc1);
                printf("    sec0: b0=%.9g b1=%.9g a1=%.9g\n", b0, bb0, a0);
                printf("    sec1: b0=%.9g b1=%.9g a1=%.9g\n", b1, bb1, a1);
            }
        }
    }
    printf("  Slot 7 best 2-sec diffs = %d\n", best2);
    return 0;
}
