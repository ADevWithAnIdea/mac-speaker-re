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
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir); FILE *f = fopen(path, "rb"); fread(in2, 4, N * 2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir); f = fopen(path, "rb"); fread(ref, 4, N * 2, f); fclose(f);

    double det_c[30];
    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int ch = 0; ch < 2; ch++) {
            det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0;
            det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2;
        }
    }
    vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);

    const int nblk = (int)((N + 511) / 512);
    float *rf_a = malloc(nblk*4), *rb_a = malloc(nblk*4);
    int *bn = malloc(nblk*4);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        bn[b] = (int)n;
        for (size_t i = 0; i < n; i++) { bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1]; }
        const float *ins[2] = { bufL, bufR }; float *outs[2] = { tmpL, tmpR };
        vDSP_biquadm(ms, ins, 1, outs, 1, n);
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(bufL, 1, &eL, n); vDSP_svesq(bufR, 1, &eR, n);
        vDSP_svesq(tmpL, 1, &bL, n); vDSP_svesq(tmpR, 1, &bR, n);
        rf_a[b] = sqrtf((eL + eR) / (float)(2*n));
        rb_a[b] = sqrtf((bL + bR) / (float)(2*n));
    }

    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);

    const char *names[] = {
        "0: 20.0f * log10f(x)",
        "1: (float)(20.0 * log10((double)x))",
        "2: 20.0f * vvlog10f(x)",
        "3: 8.6858896f * vvlogf(x)",
        "4: 6.0205999f * vvlog2f(x)",
        "5: 10.0f * log10f(x*x)",
        "6: vDSP_vdbcon(x*x, flag=0)",
        "7: 20.0f * log10f((double)rb/((double)rf+1e-6)+1e-6)",
        "8: (float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6))",
        "9: 20.0f * (logf(x) * 0.43429448f)",
        "10: 20.0f * (log2f(x) * 0.301029996f)",
        "11: 6.0206f * log2f(x)",
        "12: 8.68589f * logf(x)",
        "13: vDSP_vdbcon(x, flag=1)",
        "14: 20.0f * log10f(rb + 1e-6f*rf + 1e-12f) - 20.0f * log10f(rf + 1e-6f)",
        "15: 20.0f * log10f(x) with double r=exp(-n/4800)",
        "16: (float)(20.0*log10(x)) with fma(1-r, d-D, D)",
    };

    for (int m = 0; m < 17; m++) {
        float D = 0.0f, one = 1.0f;
        int tot_diffs = 0, blks = 0, big_blks = 0; // big_blks = blocks with |d_sf| >= 2
        int one_n = 1;
        for (int b = 0; b < nblk; b++) {
            size_t pos = (size_t)b * 512;
            size_t n = (size_t)bn[b];
            float rf = rf_a[b], rb = rb_a[b];
            float x = rb / (rf + 1e-6f) + 1e-6f;
            float d = 0.0f;
            if (m == 0 || m == 15) d = 20.0f * log10f(x);
            else if (m == 1 || m == 16) d = (float)(20.0 * log10((double)x));
            else if (m == 2) { float y; vvlog10f(&y, &x, &one_n); d = 20.0f * y; }
            else if (m == 3) { float y; vvlogf(&y, &x, &one_n); d = (float)(20.0/M_LN10) * y; }
            else if (m == 4) { float y; vvlog2f(&y, &x, &one_n); d = (float)(20.0/log2(10.0)) * y; }
            else if (m == 5) d = 10.0f * log10f(x * x);
            else if (m == 6) { float x2 = x * x; vDSP_vdbcon(&x2, 1, &one, &d, 1, 1, 0); }
            else if (m == 7) { float xd = (float)((double)rb / ((double)rf + 1e-6) + 1e-6); d = 20.0f * log10f(xd); }
            else if (m == 8) { double xd = (double)rb / ((double)rf + 1e-6) + 1e-6; d = (float)(20.0 * log10(xd)); }
            else if (m == 9) d = 20.0f * (logf(x) * (float)(1.0 / M_LN10));
            else if (m == 10) d = 20.0f * (log2f(x) * (float)(1.0 / log2(10.0)));
            else if (m == 11) d = 6.0206f * log2f(x);
            else if (m == 12) d = 8.68589f * logf(x);
            else if (m == 13) { vDSP_vdbcon(&x, 1, &one, &d, 1, 1, 1); }
            else if (m == 14) d = 20.0f * log10f(rb + 1e-6f * (rf + 1e-6f)) - 20.0f * log10f(rf + 1e-6f);

            float r = (m == 15) ? (float)exp(-(double)n / 4800.0) : expf(-(float)n / 4800.0f);
            float omr = 1.0f - r;
            D = fmaf(omr, d - D, D);
            float s_db = 0.5f * (D + 30.0f);
            if (s_db > 0.0f) s_db = 0.0f; if (s_db < -5.0f) s_db = -5.0f;
            float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
            float inv_sf = 1.0f / sf;
            int bd = 0;
            for (size_t i = 0; i < n; i++) for (int ch = 0; ch < 2; ch++) {
                float u = in2[(pos+i)*2+ch] * sf;
                if (u > clip) u = clip; else if (u < -clip) u = -clip;
                float y; vDSP_vpoly(poly, 1, &u, 1, &y, 1, 1, 3);
                y *= inv_sf;
                if (f2u(y) != f2u(ref[(pos+i)*2+ch])) bd++;
            }
            if (bd) { tot_diffs += bd; blks++; if (b==302||b==1065||b==1137||b==1163) big_blks++; }
        }
        printf("%-55s | diffs=%6d | blks=%3d | runs=%d/4\n", names[m], tot_diffs, blks, big_blks);
    }
    return 0;
}
