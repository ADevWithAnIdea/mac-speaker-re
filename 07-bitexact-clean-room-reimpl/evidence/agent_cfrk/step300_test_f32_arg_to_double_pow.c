#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N = 613134;
    float *in2 = malloc(N * 2 * 4);
    float *ref = malloc(N * 2 * 4);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir);
    FILE *f = fopen(path, "rb"); fread(in2, 4, N * 2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir);
    f = fopen(path, "rb"); fread(ref, 4, N * 2, f); fclose(f);

    double det_c[30];
    const int orders[3] = { 4, 4, 2 };
    const int sidxs[3]  = { 0, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };
    const int ishps[3]  = { 1, 1, 0 };
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int ch = 0; ch < 2; ch++) {
            det_c[s*10 + ch*5 + 0] = (double)b0; det_c[s*10 + ch*5 + 1] = (double)b1;
            det_c[s*10 + ch*5 + 2] = (double)b0; det_c[s*10 + ch*5 + 3] = (double)a1;
            det_c[s*10 + ch*5 + 4] = (double)a2;
        }
    }
    vDSP_biquadm_Setup det_setup = vDSP_biquadm_CreateSetup(det_c, 3, 2);

    const int nblk = (int)((N + 511) / 512);
    float *D_arr = malloc(nblk * 4);
    int *bn = malloc(nblk * 4);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    float D = 0.0f;
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        bn[b] = (int)n;
        for (size_t i = 0; i < n; i++) { bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1]; }
        const float *ins[2] = { bufL, bufR }; float *outs[2] = { tmpL, tmpR };
        vDSP_biquadm(det_setup, ins, 1, outs, 1, n);
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(bufL, 1, &eL, n); vDSP_svesq(bufR, 1, &eR, n);
        vDSP_svesq(tmpL, 1, &bL, n); vDSP_svesq(tmpR, 1, &bR, n);
        float rf = sqrtf((eL + eR) / (float)(2*n));
        float rb = sqrtf((bL + bR) / (float)(2*n));
        float d = 20.0f * log10f(rb / (rf + 1e-6f) + 1e-6f);
        float r = expf(-(float)n / 4800.0f);
        D = fmaf(1.0f - r, d - D, D);
        D_arr[b] = D;
    }

    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    int clean_blks[] = {188, 201, 202, 205, 244, 245, 249, 253, 260, 683, 687, 831, 842, 1092, 1132, 1134, 1150};

    const char *names[] = {
        "0: double pow(10, (double)s/20)",
        "1: double pow(10, (double)(s/20.0f))",
        "2: double pow(10, (double)(s*0.05f))",
        "3: double exp((double)(s*(float)(ln10/20)))",
        "4: double exp2((double)(s*(float)(l2_10/20)))",
        "5: double 1/pow(10, (double)(-s/20.0f))",
        "6: double 1/pow(10, (double)(-s*0.05f))",
        "7: (float)(1+1e-6f) / powf(10.0f, -s/20.0f)",
        "8: (float)(1+1e-6f) / powf(10.0f, -s*0.05f)",
        "9: (float)(1+1e-6f) / (float)pow(10, -s/20)",
        "10: double pow(10, (double)((D+30.0f)/40.0f))",
        "11: double pow(10, (double)((D+30.0f)*0.025f))",
        "12: (float)(powf(10, s/20.0f) + 1e-6f * powf(10, s/20.0f))",
        "13: (float)(pow(10, s/20) * (1.0 + (double)1e-6f))",
        "14: (float)((double)powf(10.0f, s/20.0f) * (double)(1.0f+1e-6f))",
        "15: (float)((double)powf(10.0f, s*0.05f) * (double)(1.0f+1e-6f))",
        "16: (float)((double)expf(s*(float)(ln10/20)) * (double)(1.0f+1e-6f))",
        "17: (float)((double)exp2f(s*(float)(l2_10/20)) * (double)(1.0f+1e-6f))",
        "18: (float)((double)__exp10f(s/20.0f) * (double)(1.0f+1e-6f))",
        "19: (float)((double)__exp10f(s*0.05f) * (double)(1.0f+1e-6f))",
    };

    for (int m = 0; m < 20; m++) {
        int tot_blks = 0, tot_diffs = 0, chits = 0;
        for (int b = 0; b < nblk; b++) {
            size_t pos = (size_t)b * 512;
            size_t n = (size_t)bn[b];
            float D0 = D_arr[b];
            float s = 0.5f * (D0 + 30.0f);
            if (s > 0.0f) s = 0.0f; if (s < -5.0f) s = -5.0f;
            float s2 = D0 + 30.0f;
            if (s2 > 0.0f) s2 = 0.0f; if (s2 < -10.0f) s2 = -10.0f;
            double k = (double)(1.0f + 1e-6f);
            float sf = 0.0f;
            if (m == 0) sf = (float)(pow(10.0, (double)s / 20.0) * k);
            else if (m == 1) sf = (float)(pow(10.0, (double)(s / 20.0f)) * k);
            else if (m == 2) sf = (float)(pow(10.0, (double)(s * 0.05f)) * k);
            else if (m == 3) sf = (float)(exp((double)(s * (float)(M_LN10 / 20.0))) * k);
            else if (m == 4) sf = (float)(exp2((double)(s * (float)(log2(10.0) / 20.0))) * k);
            else if (m == 5) sf = (float)(k / pow(10.0, (double)(-s / 20.0f)));
            else if (m == 6) sf = (float)(k / pow(10.0, (double)(-s * 0.05f)));
            else if (m == 7) sf = (1.0f + 1e-6f) / powf(10.0f, -s / 20.0f);
            else if (m == 8) sf = (1.0f + 1e-6f) / powf(10.0f, -s * 0.05f);
            else if (m == 9) sf = (1.0f + 1e-6f) / (float)pow(10.0, -(double)s / 20.0);
            else if (m == 10) sf = (float)(pow(10.0, (double)(s2 / 40.0f)) * k);
            else if (m == 11) sf = (float)(pow(10.0, (double)(s2 * 0.025f)) * k);
            else if (m == 12) { float t = powf(10.0f, s/20.0f); sf = t + 1e-6f * t; }
            else if (m == 13) sf = (float)(pow(10.0, (double)s / 20.0) * (1.0 + (double)1e-6f));
            else if (m == 14) sf = (float)((double)powf(10.0f, s / 20.0f) * k);
            else if (m == 15) sf = (float)((double)powf(10.0f, s * 0.05f) * k);
            else if (m == 16) sf = (float)((double)expf(s * (float)(M_LN10 / 20.0)) * k);
            else if (m == 17) sf = (float)((double)exp2f(s * (float)(log2(10.0) / 20.0)) * k);
            else if (m == 18) sf = (float)((double)__exp10f(s / 20.0f) * k);
            else if (m == 19) sf = (float)((double)__exp10f(s * 0.05f) * k);
            float inv_sf = 1.0f / sf;
            int bd = 0;
            for (size_t i = 0; i < n; i++) for (int ch = 0; ch < 2; ch++) {
                float u = in2[(pos+i)*2+ch] * sf;
                if (u > clip) u = clip; else if (u < -clip) u = -clip;
                float y; vDSP_vpoly(poly, 1, &u, 1, &y, 1, 1, 3);
                y *= inv_sf;
                if (f2u(y) != f2u(ref[(pos+i)*2+ch])) bd++;
            }
            if (bd) { tot_blks++; tot_diffs += bd; }
            for (int ci = 0; ci < 17; ci++) if (clean_blks[ci] == b && bd == 0) chits++;
        }
        printf("%-62s | hits=%2d/17 | blks=%3d | diffs=%6d\n", names[m], chits, tot_blks, tot_diffs);
    }
    return 0;
}
