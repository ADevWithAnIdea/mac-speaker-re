#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

static int test_4ch(const double *secs, int nsec, const float *ref) {
    double c4[16 * 20];
    for (int s = 0; s < nsec; s++)
        for (int ch = 0; ch < 4; ch++) {
            int base = s*20 + ch*5;
            if (ch == 2) for (int j=0;j<5;j++) c4[base+j] = secs[s*5+j];
            else { c4[base]=1.0; for (int j=1;j<5;j++) c4[base+j]=0.0; }
        }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)nsec, 4);
    float in0[512]={0}, in2[512]={0}, out0[512], out2[512];
    in2[0] = 1.0f;
    const float *ins[4] = {in0, in0, in2, in0};
    float *outs[4] = {out0, out0, out2, out0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
    int d = 0;
    for (int i = 0; i < 512; i++) if (ulpd(out2[i], ref[i]) != 0) d++;
    return d;
}

static float step(float x, int d) {
    while (d > 0) { x = nextafterf(x, 1e30f); d--; }
    while (d < 0) { x = nextafterf(x, -1e30f); d++; }
    return x;
}

int main(void) {
    float ref[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/shelf32k_N2_6dB.f32", "rb");
    fread(ref, 4, 512, f); fclose(f);

    const double PId = 3.14159265358979323846;
    double wc = tan(PId * sqrt(6000.0 * 3000.0) / 48000.0);
    double G = pow(10.0, 6.0 / 20.0), gp = pow(G, 0.25), c = sqrt(2.0);
    double wz = wc / gp, wp = wc * gp, dp = 1.0 + c*wp + wp*wp;
    float cf[5] = {
        (float)(G*(1.0 + c*wz + wz*wz)/dp),
        (float)(G*2.0*(wz*wz - 1.0)/dp),
        (float)(G*(1.0 - c*wz + wz*wz)/dp),
        (float)(2.0*(wp*wp - 1.0)/dp),
        (float)((1.0 - c*wp + wp*wp)/dp)
    };
    double s0[5] = {cf[0], cf[1], cf[2], cf[3], cf[4]};
    printf("N2_6dB @ 32k raw exact double: diffs=%d/512\n", test_4ch(s0, 1, ref));

    int best = 999; float bc[5]={0};
    for (int d0=-2;d0<=2;d0++)
    for (int d1=-2;d1<=2;d1++)
    for (int d2=-2;d2<=2;d2++)
    for (int d3=-2;d3<=2;d3++)
    for (int d4=-2;d4<=2;d4++) {
        double sd[5] = {step(cf[0],d0), step(cf[1],d1), step(cf[2],d2), step(cf[3],d3), step(cf[4],d4)};
        int df = test_4ch(sd, 1, ref);
        if (df < best) { best = df; for (int j=0;j<5;j++) bc[j]=(float)sd[j]; }
    }
    printf("N2_6dB @ 32k ±2ulp 1-sec best: diffs=%d/512\n", best);
    printf("  coeffs: [%.9g, %.9g, %.9g, %.9g, %.9g]\n", bc[0], bc[1], bc[2], bc[3], bc[4]);
    printf("  ulps from exact double: (%d, %d, %d, %d, %d)\n",
           ulpd(bc[0],cf[0]), ulpd(bc[1],cf[1]), ulpd(bc[2],cf[2]), ulpd(bc[3],cf[3]), ulpd(bc[4],cf[4]));
    return 0;
}
