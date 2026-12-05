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

static int test_4ch(const double *secs, int nsec, const float *ref, int *first_diff, int *last_diff) {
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
    if (first_diff) *first_diff = -1;
    if (last_diff) *last_diff = -1;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &out2[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) {
            if (first_diff && *first_diff < 0) *first_diff = i;
            if (last_diff) *last_diff = i;
            diffs++;
        }
    }
    return diffs;
}

static float step(float x, int d) {
    while (d > 0) { x = nextafterf(x, 1e30f); d--; }
    while (d < 0) { x = nextafterf(x, -1e30f); d++; }
    return x;
}

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char path[256];
    float ref[512];

    /* Check N2_6dB against design_cont_shelf (double) AND gain-separated (2-sec)! */
    snprintf(path, sizeof(path), "%s/shelf_N2_6dB.f32", S);
    FILE *f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);

    const double PId = 3.14159265358979323846;
    double wc = tan(PId * sqrt(6000.0 * 3000.0) / 48000.0);
    double G = pow(10.0, 6.0 / 20.0);
    double gp = pow(G, 0.25); /* 1/(2*N) for N=2 */
    double c = sqrt(2.0);
    double wz = wc / gp, wp = wc * gp;
    double dp = 1.0 + c*wp + wp*wp;
    double b0 = G * (1.0 + c*wz + wz*wz) / dp;
    double b1 = G * 2.0 * (wz*wz - 1.0) / dp;
    double b2 = G * (1.0 - c*wz + wz*wz) / dp;
    double a1 = 2.0 * (wp*wp - 1.0) / dp;
    double a2 = (1.0 - c*wp + wp*wp) / dp;
    printf("N2_6dB exact double: b0=%.9g b1=%.9g b2=%.9g a1=%.9g a2=%.9g\n", b0, b1, b2, a1, a2);
    double s1[5] = {b0, b1, b2, a1, a2};
    int fd, ld;
    printf("  1-sec exact double: diffs=%d (first=%d last=%d)\n", test_4ch(s1, 1, ref, &fd, &ld), fd, ld);

    /* Wait: try searching 1-sec around EXACT double s1 (NOT the noisy Prony fit)! */
    float cf[5] = {(float)b0, (float)b1, (float)b2, (float)a1, (float)a2};
    int best = 999;
    float bestc[5] = {0};
    for (int d0 = -2; d0 <= 2; d0++)
    for (int d1 = -2; d1 <= 2; d1++)
    for (int d2 = -2; d2 <= 2; d2++)
    for (int d3 = -2; d3 <= 2; d3++)
    for (int d4 = -2; d4 <= 2; d4++) {
        double sd[5] = {step(cf[0],d0), step(cf[1],d1), step(cf[2],d2), step(cf[3],d3), step(cf[4],d4)};
        int df = test_4ch(sd, 1, ref, NULL, NULL);
        if (df < best) { best = df; for(int j=0;j<5;j++) bestc[j]=(float)sd[j]; }
    }
    printf("  1-sec ±2ulp around exact double: best=%d/512 [%.9g, %.9g, %.9g, %.9g, %.9g]\n",
           best, bestc[0], bestc[1], bestc[2], bestc[3], bestc[4]);
    printf("  ulp offsets from exact double: (%d, %d, %d, %d, %d)\n",
           ulpd(bestc[0],cf[0]), ulpd(bestc[1],cf[1]), ulpd(bestc[2],cf[2]), ulpd(bestc[3],cf[3]), ulpd(bestc[4],cf[4]));

    /* Test gain-separated 2-sec: [G,0,0,0,0] + [b0/G, b1/G, b2/G, a1, a2] AND [1, b1/b0, b2/b0, a1, a2] + [b0,0,0,0,0]! */
    double sg1[10] = {G, 0, 0, 0, 0, b0/G, b1/G, b2/G, a1, a2};
    double sg2[10] = {b0/G, b1/G, b2/G, a1, a2, G, 0, 0, 0, 0};
    double sg3[10] = {b0, 0, 0, 0, 0, 1.0, b1/b0, b2/b0, a1, a2};
    double sg4[10] = {1.0, b1/b0, b2/b0, a1, a2, b0, 0, 0, 0, 0};
    printf("  2-sec G-first:  diffs=%d\n", test_4ch(sg1, 2, ref, NULL, NULL));
    printf("  2-sec G-last:   diffs=%d\n", test_4ch(sg2, 2, ref, NULL, NULL));
    printf("  2-sec b0-first: diffs=%d\n", test_4ch(sg3, 2, ref, NULL, NULL));
    printf("  2-sec b0-last:  diffs=%d\n", test_4ch(sg4, 2, ref, NULL, NULL));

    /* WAIT A SECOND! What about N2_6dB as 2-sec split into TWO 2nd-order sections (pole@wp, zero@wc) + (zero@wz, pole@wc)!!
     * Just like split_n1 = 1 did for N=1!! CHECK THIS!! */
    double dc = 1.0 + c*wc + wc*wc;
    double split2[10] = {
        /* sec0: pole @ wp, zero @ wc, gain = A = sqrt(G) at inf */
        G*(1.0 + c*wc + wc*wc)/dp / sqrt(G), G*2.0*(wc*wc - 1.0)/dp / sqrt(G), G*(1.0 - c*wc + wc*wc)/dp / sqrt(G),
        2.0*(wp*wp - 1.0)/dp, (1.0 - c*wp + wp*wp)/dp,
        /* sec1: zero @ wz, pole @ wc, gain = A at inf */
        sqrt(G)*(1.0 + c*wz + wz*wz)/dc, sqrt(G)*2.0*(wz*wz - 1.0)/dc, sqrt(G)*(1.0 - c*wz + wz*wz)/dc,
        2.0*(wc*wc - 1.0)/dc, (1.0 - c*wc + wc*wc)/dc
    };
    printf("  2-sec split@wc: diffs=%d\n", test_4ch(split2, 2, ref, NULL, NULL));

    /* WAIT A SECOND! Check ref[200..220] of N2_6dB to see when it decays to 0! */
    int last_nz = 0;
    for (int i = 0; i < 512; i++) if (ref[i] != 0.0f) last_nz = i;
    printf("  N2_6dB last nonzero sample: t=%d (val=%.3e)\n", last_nz, ref[last_nz]);
    return 0;
}
