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
    for (int s = 0; s < nsec; s++)
        for (int ch = 0; ch < 4; ch++) {
            int base = s*20 + ch*5;
            if (ch == 2) for (int j=0;j<5;j++) c4[base+j] = secs[s*5+j];
            else { c4[base]=1.0; for (int j=1;j<5;j++) c4[base+j]=0.0; }
        }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)nsec, 4);
    float in0[512]={0}, in2[512]={0}, out0[512]; in2[0]=1.0f;
    const float *ins[4]={in0,in0,in2,in0}; float *outs[4]={out0,out0,out2,out0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
}

int main(void) {
    float ref[512], out[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/shelf_N1_6dB.f32", "rb");
    fread(ref, 4, 512, f); fclose(f);

    /* Print out vs ref for fwd(A,A) best from crack_n1_l2.c */
    double s2[10] = {
        1.34785008f, -1.0342418f, 0, -0.686391652f, 0,
        1.36454463f, -1.13187134f, 0, -0.767327011f, 0
    };
    run4(s2, 2, out);
    printf("N1_6dB fwd(A,A) best (313 diffs) t=0..25:\n");
    for (int i = 0; i < 25; i++)
        printf("  t=%2d: ref=%+.9g  out=%+.9g  diff=%+.3e  ulp=%+d\n", i, ref[i], out[i], out[i]-ref[i], ulpd(out[i], ref[i]));
    printf("... and t=100, 150, 200, 250, 270:\n");
    int ts[5] = {100, 150, 200, 250, 270};
    for (int j = 0; j < 5; j++) { int i = ts[j];
        printf("  t=%3d: ref=%+.9g  out=%+.9g  ulp=%+d\n", i, ref[i], out[i], ulpd(out[i], ref[i]));
    }
    return 0;
}
