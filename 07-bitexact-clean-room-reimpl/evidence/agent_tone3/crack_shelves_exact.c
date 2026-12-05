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

static void solve_1sec_2nd(const char *nm, const char *path) {
    float ref[512];
    FILE *f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
    /* Solve 2nd-order biquad from ref[0..4]:
       h[3] + a1*h[2] + a2*h[1] = 0
       h[4] + a1*h[3] + a2*h[2] = 0 */
    double h0=ref[0], h1=ref[1], h2=ref[2], h3=ref[3], h4=ref[4];
    double det = h2*h2 - h1*h3;
    double a1 = -(h3*h2 - h1*h4) / det;
    double a2 = -(h2*h4 - h3*h3) / det;
    double b0 = h0;
    double b1 = h1 + a1*h0;
    double b2 = h2 + a1*h1 + a2*h0;
    printf("\n=== %s (2nd-order fit) ===\n", nm);
    printf("  est: b0=%.9g b1=%.9g b2=%.9g a1=%.9g a2=%.9g\n", b0, b1, b2, a1, a2);
    double s0[5] = {(float)b0, (float)b1, (float)b2, (float)a1, (float)a2};
    printf("  raw f32 diffs=%d/512\n", test_4ch(s0, 1, ref));
    /* Coordinate descent in ±4 ULP */
    float c[5] = {(float)b0, (float)b1, (float)b2, (float)a1, (float)a2};
    int best = test_4ch(s0, 1, ref);
    for (int pass = 0; pass < 4 && best > 0; pass++) {
        for (int idx = 0; idx < 5; idx++) {
            float orig = c[idx];
            int bd = 0;
            for (int d = -4; d <= 4; d++) {
                c[idx] = step(orig, d);
                double sd[5] = {c[0], c[1], c[2], c[3], c[4]};
                int df = test_4ch(sd, 1, ref);
                if (df < best) { best = df; bd = d; }
            }
            c[idx] = step(orig, bd);
        }
    }
    /* Also try pairs (b1,a1) and (b2,a2) */
    if (best > 0) {
        float c0=c[0], c1=c[1], c2=c[2], c3=c[3], c4_=c[4];
        for (int d3 = -3; d3 <= 3 && best > 0; d3++)
        for (int d4 = -3; d4 <= 3 && best > 0; d4++)
        for (int d1 = -3; d1 <= 3 && best > 0; d1++)
        for (int d2 = -3; d2 <= 3 && best > 0; d2++) {
            double sd[5] = {c0, step(c1,d1), step(c2,d2), step(c3,d3), step(c4_,d4)};
            int df = test_4ch(sd, 1, ref);
            if (df < best) { best = df; c[1]=(float)sd[1]; c[2]=(float)sd[2]; c[3]=(float)sd[3]; c[4]=(float)sd[4]; }
        }
    }
    printf("  EXACT best=%d/512: b0=%.9g b1=%.9g b2=%.9g a1=%.9g a2=%.9g\n",
           best, c[0], c[1], c[2], c[3], c[4]);
}

static void test_n1(const char *nm, const char *path, double g, double f0, double f1) {
    float ref[512];
    FILE *f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    int is_hs = f0 > f1;
    double f_hi = is_hs ? f0 : f1, f_lo = is_hs ? f1 : f0;
    double G = pow(10.0, g / 20.0), A = sqrt(G);
    double wc = tan(PId * sqrt(f_lo * f_hi) / 48000.0);
    double wc_pif = tan((double)PIf * sqrt(f_lo * f_hi) / 48000.0);
    printf("\n=== %s (N=1) ===\n", nm);
    /* Test 1-sec exact vs PIf vs f32, AND 2-sec (split_n1) with PId / PIf / f32 / cot! */
    for (int m = 0; m < 8; m++) {
        double w = (m & 1) ? wc_pif : wc;
        double Gm = (m & 2) ? (double)powf(10.0f, (float)g / 20.0f) : G;
        double Am = (m & 2) ? (double)sqrtf((float)Gm) : A;
        if (m < 4) {
            /* 1-sec */
            double wp = is_hs ? w * Am : w / Am;
            double wz = is_hs ? w / Am : w * Am;
            double sc = is_hs ? Gm : 1.0;
            double d = 1.0 + wp;
            double s[5] = {sc*(1.0+wz)/d, sc*(wz-1.0)/d, 0.0, (wp-1.0)/d, 0.0};
            printf("  1-sec m=%d (pif=%d f32G=%d): diffs=%d/512\n", m, m&1, (m>>1)&1, test_4ch(s, 1, ref));
        } else {
            /* 2-sec split */
            double d0 = is_hs ? (1.0/Am + w) : (1.0 + w/Am);
            double d1 = 1.0 + w;
            double s[10];
            if (is_hs) {
                s[0]=(1.0+w)/d0; s[1]=(w-1.0)/d0; s[2]=0; s[3]=(w-1.0/Am)/d0; s[4]=0;
                s[5]=(Am+w)/d1;  s[6]=(w-Am)/d1;  s[7]=0; s[8]=(w-1.0)/d1;    s[9]=0;
            } else {
                s[0]=(1.0+w)/d0;    s[1]=(w-1.0)/d0;    s[2]=0; s[3]=(w/Am-1.0)/d0; s[4]=0;
                s[5]=(1.0+w*Am)/d1; s[6]=(w*Am-1.0)/d1; s[7]=0; s[8]=(w-1.0)/d1;    s[9]=0;
            }
            printf("  2-sec m=%d (pif=%d f32G=%d): diffs=%d/512\n", m, m&1, (m>>1)&1, test_4ch(s, 2, ref));
        }
    }
    /* ALSO test 1-sec with 1st-order Butterworth cot_w style or f32! */
    float b0 = ref[0];
    double p = (double)ref[2] / (double)ref[1];
    float a1 = (float)(-p);
    float b1 = (float)((double)ref[1] + (-p)*(double)b0);
    /* Check if 1-sec with ANY (b0,b1,b2,a1,a2) near (b0,b1,0,a1,0) hits 0/512! */
    int best1 = 999;
    float bestc[3] = {0};
    for (int d0 = -2; d0 <= 2; d0++)
    for (int d1 = -10; d1 <= 10; d1++)
    for (int da = -10; da <= 10; da++) {
        double s[5] = {step(b0,d0), step(b1,d1), 0.0, step(a1,da), 0.0};
        int df = test_4ch(s, 1, ref);
        if (df < best1) { best1 = df; bestc[0]=(float)s[0]; bestc[1]=(float)s[1]; bestc[2]=(float)s[3]; }
    }
    printf("  1-sec ±10ulp search: best=%d/512 (b0=%.9g b1=%.9g a1=%.9g)\n", best1, bestc[0], bestc[1], bestc[2]);
}

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char p[256];
    snprintf(p, sizeof(p), "%s/shelf_N2_6dB.f32", S); solve_1sec_2nd("N2_6dB (HS +6dB 6k/3k)", p);
    snprintf(p, sizeof(p), "%s/shelf_N2_LS.f32", S);  solve_1sec_2nd("N2_LS (LS +6dB 3k/6k)", p);
    snprintf(p, sizeof(p), "%s/shelf_N1_orig.f32", S); test_n1("N1_orig", p, 1.3668289184570312, 1539.9212646484375, 1026.6142578125);
    snprintf(p, sizeof(p), "%s/shelf_N1_6dB.f32", S);  test_n1("N1_6dB",  p, 6.0, 4000.0, 1000.0);
    snprintf(p, sizeof(p), "%s/shelf_N1_3dB.f32", S);  test_n1("N1_3dB",  p, 3.0, 6000.0, 3000.0);
    snprintf(p, sizeof(p), "%s/shelf_N1_cut.f32", S);  test_n1("N1_cut",  p, -6.0, 4000.0, 1000.0);
    snprintf(p, sizeof(p), "%s/shelf_N1_LS.f32", S);   test_n1("N1_LS",   p, 6.0, 1000.0, 4000.0);
    return 0;
}
