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
    float *eL_a = malloc(nblk*4), *eR_a = malloc(nblk*4), *bL_a = malloc(nblk*4), *bR_a = malloc(nblk*4);
    float *rf_iv = malloc(nblk*4), *rb_iv = malloc(nblk*4);
    int *bn = malloc(nblk*4);
    float bufL[512], bufR[512], tmpL[512], tmpR[512], tmpI[1024];
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        bn[b] = (int)n;
        for (size_t i = 0; i < n; i++) { bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1]; }
        const float *ins[2] = { bufL, bufR };
        float *outs[2] = { tmpL, tmpR };
        vDSP_biquadm(det_setup, ins, 1, outs, 1, n);
        vDSP_svesq(bufL, 1, &eL_a[b], n); vDSP_svesq(bufR, 1, &eR_a[b], n);
        vDSP_svesq(tmpL, 1, &bL_a[b], n); vDSP_svesq(tmpR, 1, &bR_a[b], n);
        vDSP_rmsqv(in2 + pos*2, 1, &rf_iv[b], 2*n);
        for (size_t i = 0; i < n; i++) { tmpI[2*i] = tmpL[i]; tmpI[2*i+1] = tmpR[i]; }
        vDSP_rmsqv(tmpI, 1, &rb_iv[b], 2*n);
    }

    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);

    // 1. Check omr = 1 - r perturbation (+/- 4 ULP) with both log10f and vdbcon, AND check double D!
    float r0 = expf(-512.0f / (0.1f * 48000.0f));
    float omr0 = 1.0f - r0;
    printf("r0 = %.9f (0x%08x), omr0 = %.9f (0x%08x), double 1-exp(-512/4800) = %.9f (f32=0x%08x)\n",
           r0, f2u(r0), omr0, f2u(omr0), 1.0 - exp(-512.0/4800.0), f2u((float)(1.0 - exp(-512.0/4800.0))));

    for (int lm = 0; lm < 2; lm++) {
        for (int du_omr = -3; du_omr <= 3; du_omr++) {
            float D = 0.0f, one = 1.0f;
            int tot_diffs = 0, blks = 0;
            for (int b = 0; b < nblk; b++) {
                size_t pos = (size_t)b * 512;
                size_t n = (size_t)bn[b];
                float rf = sqrtf((eL_a[b] + eR_a[b]) / (float)(2*n));
                float rb = sqrtf((bL_a[b] + bR_a[b]) / (float)(2*n));
                float x = rb / (rf + 1e-6f) + 1e-6f;
                float d;
                if (lm == 0) d = 20.0f * log10f(x);
                else vDSP_vdbcon(&x, 1, &one, &d, 1, 1, 1);
                float omr = (n == 512) ? u2f(f2u(omr0) + (uint32_t)du_omr) : (1.0f - expf(-(float)n / 4800.0f));
                D = fmaf(omr, d - D, D);
                float s_db = 0.5f * (D + 30.0f);
                if (s_db > 0.0f) s_db = 0.0f;
                if (s_db < -5.0f) s_db = -5.0f;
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
                if (bd) { tot_diffs += bd; blks++; }
            }
            if (blks < 80)
                printf("lm=%s du_omr=%+d: diffs=%6d blks=%3d\n", lm?"vdbcon":"log10f", du_omr, tot_diffs, blks);
        }
    }

    // 2. Test double D vs float D, and rms variants (vDSP_rmsqv interleaved, 0.5*(rmsqvL+rmsqvR), measqv)
    for (int mode = 0; mode < 6; mode++) {
        double Dd = 0.0; float Df = 0.0f, one = 1.0f;
        int tot_diffs = 0, blks = 0;
        for (int b = 0; b < nblk; b++) {
            size_t pos = (size_t)b * 512;
            size_t n = (size_t)bn[b];
            float rf, rb;
            if (mode == 0 || mode == 1 || mode == 2) {
                rf = sqrtf((eL_a[b] + eR_a[b]) / (float)(2*n));
                rb = sqrtf((bL_a[b] + bR_a[b]) / (float)(2*n));
            } else if (mode == 3) {
                rf = rf_iv[b]; rb = rb_iv[b];
            } else if (mode == 4) {
                rf = sqrtf(0.5f * (eL_a[b] / (float)n + eR_a[b] / (float)n));
                rb = sqrtf(0.5f * (bL_a[b] / (float)n + bR_a[b] / (float)n));
            } else {
                rf = (sqrtf(eL_a[b]/(float)n) + sqrtf(eR_a[b]/(float)n)) * 0.5f;
                rb = (sqrtf(bL_a[b]/(float)n) + sqrtf(bR_a[b]/(float)n)) * 0.5f;
            }
            float s_db;
            if (mode == 0) { // double D, double log10, double exp
                double d = 20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6);
                double r = exp(-(double)n / 4800.0);
                Dd = Dd + (1.0 - r) * (d - Dd);
                s_db = (float)(0.5 * (Dd + 30.0));
            } else if (mode == 1) { // double D, f32 log10f, double exp
                double d = (double)(20.0f * log10f(rb / (rf + 1e-6f) + 1e-6f));
                double r = exp(-(double)n / 4800.0);
                Dd = Dd + (1.0 - r) * (d - Dd);
                s_db = (float)(0.5 * (Dd + 30.0));
            } else if (mode == 2) { // double D, vdbcon, double exp
                float x = rb / (rf + 1e-6f) + 1e-6f, d2;
                vDSP_vdbcon(&x, 1, &one, &d2, 1, 1, 1);
                double r = exp(-(double)n / 4800.0);
                Dd = Dd + (1.0 - r) * ((double)d2 - Dd);
                s_db = (float)(0.5 * (Dd + 30.0));
            } else {
                float d = 20.0f * log10f(rb / (rf + 1e-6f) + 1e-6f);
                float r = expf(-(float)n / 4800.0f);
                Df = fmaf(1.0f - r, d - Df, Df);
                s_db = 0.5f * (Df + 30.0f);
            }
            if (s_db > 0.0f) s_db = 0.0f;
            if (s_db < -5.0f) s_db = -5.0f;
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
            if (bd) { tot_diffs += bd; blks++; }
        }
        printf("mode %d: diffs=%6d blks=%3d\n", mode, tot_diffs, blks);
    }
    return 0;
}
