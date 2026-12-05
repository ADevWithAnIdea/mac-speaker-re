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
static float step(float x, int d) {
    while (d > 0) { x = nextafterf(x, 1e30f); d--; }
    while (d < 0) { x = nextafterf(x, -1e30f); d++; }
    return x;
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
    float in0[512]={0}, in2[512]={0}, out0[512], out2[512]; in2[0]=1.0f;
    const float *ins[4]={in0,in0,in2,in0}; float *outs[4]={out0,out0,out2,out0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
    int d = 0; for (int i=0;i<512;i++) if (ulpd(out2[i], ref[i])) d++;
    return d;
}

typedef struct { const char *nm; const char *file; float g, f0, f1; float ref[512]; } N1Case;

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    N1Case C[5] = {
        {"N1_orig", "shelf32k_N1_orig.f32", 1.3668289184570312f, 1539.9212646484375f, 1026.6142578125f},
        {"N1_6dB",  "shelf_N1_6dB.f32",     6.0f, 4000.0f, 1000.0f},
        {"N1_3dB",  "shelf_N1_3dB.f32",     3.0f, 6000.0f, 3000.0f},
        {"N1_cut",  "shelf_N1_cut.f32",    -6.0f, 4000.0f, 1000.0f},
        {"N1_LS",   "shelf32k_N1_LS.f32",   6.0f, 1000.0f, 4000.0f},
    };
    const double PId = 3.14159265358979323846;

    for (int i = 0; i < 5; i++) {
        char p[256]; snprintf(p, sizeof(p), "%s/%s", S, C[i].file);
        FILE *f = fopen(p, "rb"); fread(C[i].ref, 4, 512, f); fclose(f);
        int is_hs = C[i].f0 > C[i].f1;
        double f_hi = is_hs ? C[i].f0 : C[i].f1, f_lo = is_hs ? C[i].f1 : C[i].f0;
        double wc = tan(PId * sqrt(f_lo * f_hi) / 48000.0);
        double G = pow(10.0, (double)C[i].g / 20.0), A = sqrt(G);
        double wp = is_hs ? wc*A : wc/A;
        double wz = is_hs ? wc/A : wc*A;
        double sc = is_hs ? G : 1.0;

        /* Multiply (s + wc)(s + wz) / ((s + wp)(s + wc)) -> bilinear 2nd-order section!
           (1+wc + (wc-1)z^-1) * (1+wz + (wz-1)z^-1) / ((1+wp + (wp-1)z^-1) * (1+wc + (wc-1)z^-1)) */
        double d0 = 1.0 + wp, d1 = 1.0 + wc;
        double a0 = d0 * d1;
        double a1 = (d0*(wc-1.0) + d1*(wp-1.0)) / a0;
        double a2 = ((wp-1.0)*(wc-1.0)) / a0;
        double b0 = sc * ((1.0+wc)*(1.0+wz)) / a0;
        double b1 = sc * ((1.0+wc)*(wz-1.0) + (1.0+wz)*(wc-1.0)) / a0;
        double b2 = sc * ((wc-1.0)*(wz-1.0)) / a0;

        double s[5] = {b0, b1, b2, a1, a2};
        printf("=== %s as SINGLE 2nd-order section ===\n", C[i].nm);
        printf("  exact double: diffs=%d/512  [%.8g, %.8g, %.8g, %.8g, %.8g]\n",
               test_4ch(s, 1, C[i].ref), b0, b1, b2, a1, a2);

        /* Search ±2 ULP on this 2nd-order section! */
        float cf[5] = {(float)b0, (float)b1, (float)b2, (float)a1, (float)a2};
        int best = 999; float bc[5]={0};
        for (int e0=-2;e0<=2;e0++)
        for (int e1=-2;e1<=2;e1++)
        for (int e2=-2;e2<=2;e2++)
        for (int e3=-2;e3<=2;e3++)
        for (int e4=-2;e4<=2;e4++) {
            double sd[5] = {step(cf[0],e0), step(cf[1],e1), step(cf[2],e2), step(cf[3],e3), step(cf[4],e4)};
            int df = test_4ch(sd, 1, C[i].ref);
            if (df < best) { best = df; for (int j=0;j<5;j++) bc[j]=(float)sd[j]; }
        }
        printf("  ±2ulp best: diffs=%d/512  ulps=(%d,%d,%d,%d,%d)\n", best,
               ulpd(bc[0],cf[0]), ulpd(bc[1],cf[1]), ulpd(bc[2],cf[2]), ulpd(bc[3],cf[3]), ulpd(bc[4],cf[4]));
    }
    return 0;
}
