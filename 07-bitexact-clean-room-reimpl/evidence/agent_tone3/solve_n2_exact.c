#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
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

static float step(float x, int d) {
    while (d > 0) { x = nextafterf(x, 1e30f); d--; }
    while (d < 0) { x = nextafterf(x, -1e30f); d++; }
    return x;
}

static void analyze_n2(const char *nm, const char *path, int is_hs) {
    float ref[512];
    FILE *f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
    /* Fit a1, a2 via least squares over h[3..30] (much more accurate than h[1..4]!) */
    double s11=0, s12=0, s22=0, r1=0, r2=0;
    for (int n = 3; n < 30; n++) {
        double x1 = ref[n-1], x2 = ref[n-2], y = -ref[n];
        s11 += x1*x1; s12 += x1*x2; s22 += x2*x2;
        r1 += x1*y; r2 += x2*y;
    }
    double det = s11*s22 - s12*s12;
    double a1 = (r1*s22 - r2*s12) / det;
    double a2 = (s11*r2 - s12*r1) / det;
    double b0 = ref[0];
    double b1 = ref[1] + a1*ref[0];
    double b2 = ref[2] + a1*ref[1] + a2*ref[0];
    printf("\n=== %s (LS fit over h[3..29]) ===\n", nm);
    printf("  LS fit: b0=%.9g b1=%.9g b2=%.9g a1=%.9g a2=%.9g\n", b0, b1, b2, a1, a2);
    double sd0[5] = {(float)b0, (float)b1, (float)b2, (float)a1, (float)a2};
    printf("  raw LS f32 diffs=%d/512\n", test_4ch(sd0, 1, ref));

    /* Search ±2 ULP around LS fit! */
    float cf[5] = {(float)b0, (float)b1, (float)b2, (float)a1, (float)a2};
    int best = 999; float bc[5] = {0};
    for (int d0 = -1; d0 <= 1; d0++)
    for (int d3 = -3; d3 <= 3; d3++)
    for (int d4 = -3; d4 <= 3; d4++) {
        float ca1 = step(cf[3], d3), ca2 = step(cf[4], d4), cb0 = step(cf[0], d0);
        float cb1_e = (float)((double)ref[1] + (double)ca1*(double)cb0);
        float cb2_e = (float)((double)ref[2] + (double)ca1*(double)ref[1] + (double)ca2*(double)cb0);
        for (int d1 = -2; d1 <= 2; d1++)
        for (int d2 = -2; d2 <= 2; d2++) {
            double sd[5] = {cb0, step(cb1_e, d1), step(cb2_e, d2), ca1, ca2};
            int df = test_4ch(sd, 1, ref);
            if (df < best) { best = df; for (int j=0;j<5;j++) bc[j]=(float)sd[j]; }
        }
    }
    printf("  EXACT best=%d/512: b0=%.9g b1=%.9g b2=%.9g a1=%.9g a2=%.9g\n",
           best, bc[0], bc[1], bc[2], bc[3], bc[4]);

    /* Invert (b0,b1,b2,a1,a2) to (wp, cp, wz, cz, DC, Nyq)! */
    double dc = (b0 + b1 + b2) / (1.0 + a1 + a2);
    double nyq = (b0 - b1 + b2) / (1.0 - a1 + a2);
    double wp = sqrt((1.0 + a2 + a1) / (1.0 + a2 - a1));
    double cp = ((1.0 - a2) / (1.0 + a2)) * (1.0 + wp*wp) / wp;
    double wz = sqrt((b0 + b2 + b1) / (b0 + b2 - b1));
    double cz = ((b0 - b2) / (b0 + b2)) * (1.0 + wz*wz) / wz;
    const double PId = 3.14159265358979323846;
    double wc_ex = tan(PId * sqrt(6000.0 * 3000.0) / 48000.0);
    double G_ex = pow(10.0, 6.0 / 20.0);
    double gp = pow(G_ex, 0.25);
    double wp_ex = is_hs ? wc_ex * gp : wc_ex / gp;
    double wz_ex = is_hs ? wc_ex / gp : wc_ex * gp;
    printf("  DC=%.9f  Nyq=%.9f  (G_ex=%.9f)\n", dc, nyq, G_ex);
    printf("  wp=%.9f (ex=%.9f, rel=%+.3e)  cp=%.9f (sqrt2=%.9f, rel=%+.3e)\n",
           wp, wp_ex, (wp-wp_ex)/wp_ex, cp, sqrt(2.0), (cp-sqrt(2.0))/sqrt(2.0));
    printf("  wz=%.9f (ex=%.9f, rel=%+.3e)  cz=%.9f (sqrt2=%.9f, rel=%+.3e)\n",
           wz, wz_ex, (wz-wz_ex)/wz_ex, cz, sqrt(2.0), (cz-sqrt(2.0))/sqrt(2.0));
    printf("  sqrt(wp*wz)=%.9f (wc_ex=%.9f, rel=%+.3e)  wp/wz=%.9f (sqrt(G)=%.9f, rel=%+.3e)\n",
           sqrt(wp*wz), wc_ex, (sqrt(wp*wz)-wc_ex)/wc_ex, wp/wz, is_hs?sqrt(G_ex):1.0/sqrt(G_ex),
           (wp/wz - (is_hs?sqrt(G_ex):1.0/sqrt(G_ex))) / (is_hs?sqrt(G_ex):1.0/sqrt(G_ex)));
}

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char p[256];
    snprintf(p, sizeof(p), "%s/shelf_N2_6dB.f32", S); analyze_n2("N2_6dB (HS)", p, 1);
    snprintf(p, sizeof(p), "%s/shelf_N2_LS.f32", S);  analyze_n2("N2_LS (LS)", p, 0);
    return 0;
}
