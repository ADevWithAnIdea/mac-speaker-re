#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int test_bqm(const double *c, int nsec, const float *ref) {
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c, nsec, 1);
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
    fread(ref2,4,512,f2); for(int i=0;i<512;i++) ref2[i]=-ref2[i]; fread(ref7,4,512,f7); fclose(f2); fclose(f7);

    // 1. Slot 7: SINGLE 1st-order section! Check h[0], h[1], h[2] directly!
    // h[0] = b0, h[1] = b1 - a1*b0, h[2] = -a1*h[1] => a1 = -h[2]/h[1], b1 = h[1] + a1*b0!
    double b0_7d = ref7[0];
    double a1_7d = -(double)ref7[2] / (double)ref7[1];
    double b1_7d = (double)ref7[1] + a1_7d * b0_7d;
    printf("=== Slot 7 (1-sec 1st-order) exact from h[0..2] ===\n");
    printf("  est: b0=%.9g  b1=%.9g  a1=%.9g\n", b0_7d, b1_7d, a1_7d);
    float b0_7 = (float)b0_7d, b1_7 = (float)b1_7d, a1_7 = (float)a1_7d;
    for (int db0=-2; db0<=2; db0++)
    for (int db1=-2; db1<=2; db1++)
    for (int da1=-2; da1<=2; da1++) {
        float bb0=u2f(f2u(b0_7)+db0), bb1=u2f(f2u(b1_7)+db1), aa1=u2f(f2u(a1_7)+da1);
        double c[5] = { bb0, bb1, 0, aa1, 0 };
        int df = test_bqm(c, 1, ref7);
        if (df <= 500) printf("  1-sec diffs=%d | b0=%.9g (0x%08x) b1=%.9g (0x%08x) a1=%.9g (0x%08x)\n",
                             df, bb0, f2u(bb0), bb1, f2u(bb1), aa1, f2u(aa1));
    }

    // 2. Slot 2 (LP4 @ 2495.068603515625 Hz): also check ref2[0] = b0_0 * b0_1!
    // And search +-2 ULP on a1_0, a2_0, a1_1, a2_1, b0_0, b0_1!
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
    printf("\n=== Slot 2 ref2[0]=%.9g vs s0_b0*s1_b0=%.9g ===\n", ref2[0], s0_b0 * s1_b0);
    // Note: in vDSP_biquadm, ref2[0] = b0_0 * b0_1! Test exact b0_0, b0_1 combos matching ref2[0] first!
    // Also test BOTH section orders (sec0, sec1) and (sec1, sec0)!
    int found2 = 0;
    for (int rev = 0; rev <= 1; rev++) {
      for (int db0=-3; db0<=3; db0++)
      for (int db1=-3; db1<=3; db1++) {
        float b0 = u2f(f2u(s0_b0)+db0), b1 = u2f(f2u(s1_b0)+db1);
        float prod = b0 * b1;
        if (f2u(prod) != f2u(ref2[0])) continue;
        for (int d0a1=-2; d0a1<=2; d0a1++)
        for (int d0a2=-2; d0a2<=2; d0a2++)
        for (int d1a1=-2; d1a1<=2; d1a1++)
        for (int d1a2=-2; d1a2<=2; d1a2++) {
            float a1_0 = u2f(f2u(s0_a1)+d0a1), a2_0 = u2f(f2u(s0_a2)+d0a2);
            float a1_1 = u2f(f2u(s1_a1)+d1a1), a2_1 = u2f(f2u(s1_a2)+d1a2);
            double c[10];
            if (!rev) {
                double t[10]={b0,2*b0,b0,a1_0,a2_0, b1,2*b1,b1,a1_1,a2_1}; memcpy(c,t,sizeof(c));
            } else {
                double t[10]={b1,2*b1,b1,a1_1,a2_1, b0,2*b0,b0,a1_0,a2_0}; memcpy(c,t,sizeof(c));
            }
            int df = test_bqm(c, 2, ref2);
            if (df == 0) {
                printf("  SLOT 2 EXACT 0/512! rev=%d db=(%d,%d) da0=(%d,%d) da1=(%d,%d)\n",
                       rev, db0, db1, d0a1, d0a2, d1a1, d1a2);
                printf("    sec0: b0=%.9g a1=%.9g a2=%.9g (norm_b0=%.9g)\n", b0, a1_0, a2_0, ((1+a2_0)+a1_0)*0.25f);
                printf("    sec1: b0=%.9g a1=%.9g a2=%.9g (norm_b0=%.9g)\n", b1, a1_1, a2_1, ((1+a2_1)+a1_1)*0.25f);
                found2 = 1;
            }
        }
      }
    }
    if (!found2) printf("  Slot 2 not found with b1=2*b0; checking ref2[0..5]!\n");
    return 0;
}
