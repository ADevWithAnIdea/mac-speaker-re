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
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char path[256];
    float ref[512], out[512];

    /* 1. Inspect N1_LS (16 diffs) */
    snprintf(path, sizeof(path), "%s/shelf_N1_LS.f32", S);
    FILE *f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
    double s_ls[5] = {1.0848527f, -0.744633794f, 0.0, -0.829486609f, 0.0};
    run4(s_ls, 1, out);
    printf("=== N1_LS (16 diffs) first 20 diffs ===\n");
    int shown = 0;
    for (int i = 0; i < 512 && shown < 25; i++) {
        int u = ulpd(out[i], ref[i]);
        if (u != 0) { printf("  t=%3d: ref=%+.9g  out=%+.9g  ulp=%+d\n", i, ref[i], out[i], u); shown++; }
    }

    /* 2. Inspect N2_6dB: check 2nd-order residual h[n] + a1*h[n-1] + a2*h[n-2] for n=3..20! */
    snprintf(path, sizeof(path), "%s/shelf_N2_6dB.f32", S);
    f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
    double s_n2[5] = {1.74843585f, -2.35965419f, 0.899245799f, -1.11079371f, 0.398819774f};
    run4(s_n2, 1, out);
    printf("\n=== N2_6dB first 15 samples ===\n");
    for (int i = 0; i < 15; i++)
        printf("  t=%2d: ref=%+.9g  out=%+.9g  diff=%+.3e  ulp=%+d\n", i, ref[i], out[i], out[i]-ref[i], ulpd(out[i], ref[i]));

    /* WAIT A SECOND! Check Prony residual of N2_6dB: is N2_6dB REALLY 2nd order, or 3rd/4th order?!
       Check det of 3x3 Hankel matrix H[1..3, 1..3] vs 2x2! */
    double h[12]; for (int i = 0; i < 12; i++) h[i] = ref[i];
    double det2 = h[1]*h[3] - h[2]*h[2];
    double det3 = h[1]*(h[3]*h[5]-h[4]*h[4]) - h[2]*(h[2]*h[5]-h[3]*h[4]) + h[3]*(h[2]*h[4]-h[3]*h[3]);
    printf("  N2_6dB Hankel det2=%.6e  det3=%.6e  det3/|det2|^1.5=%.3e\n", det2, det3, det3/pow(fabs(det2),1.5));

    /* Check N1_orig Hankel det2! */
    snprintf(path, sizeof(path), "%s/shelf_N1_orig.f32", S);
    f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
    for (int i = 0; i < 12; i++) h[i] = ref[i];
    double d2_n1 = h[1]*h[3] - h[2]*h[2];
    printf("  N1_orig Hankel det2=%.6e  (h1*h3=%.9e, h2^2=%.9e, rel=%.3e)\n", d2_n1, h[1]*h[3], h[2]*h[2], d2_n1/(h[2]*h[2]));
    return 0;
}
