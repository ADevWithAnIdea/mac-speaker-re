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

    // Check d_blk(1e-6f) under every log variant!
    float x0 = 1e-6f, one = 1.0f, db_vdsp = 0.0f;
    vDSP_vdbcon(&x0, 1, &one, &db_vdsp, 1, 1, 1);
    float db_log10f = 20.0f * log10f(x0);
    float db_log10d = (float)(20.0 * log10((double)x0));
    float db_logf   = (20.0f / logf(10.0f)) * logf(x0);
    float db_log2f  = (20.0f / log2f(10.0f)) * log2f(x0);
    float db_logf2  = 20.0f * (logf(x0) / logf(10.0f));
    float db_log2f2 = 20.0f * (log2f(x0) / log2f(10.0f));
    printf("d_blk(1e-6f):\n");
    printf("  20*log10f = %.9f (0x%08x)\n", db_log10f, f2u(db_log10f));
    printf("  20*log10d = %.9f (0x%08x)\n", db_log10d, f2u(db_log10d));
    printf("  vdbcon    = %.9f (0x%08x)\n", db_vdsp,   f2u(db_vdsp));
    printf("  c*logf    = %.9f (0x%08x)\n", db_logf,   f2u(db_logf));
    printf("  c*log2f   = %.9f (0x%08x)\n", db_log2f,  f2u(db_log2f));
    printf("  20*(ln/ln10)=%.9f (0x%08x)\n", db_logf2, f2u(db_logf2));
    printf("  20*(l2/l2_10)=%.9f(0x%08x)\n", db_log2f2,f2u(db_log2f2));

    // Setup detector biquadm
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
            det_c[s*10 + ch*5 + 0] = (double)b0;
            det_c[s*10 + ch*5 + 1] = (double)b1;
            det_c[s*10 + ch*5 + 2] = (double)b0;
            det_c[s*10 + ch*5 + 3] = (double)a1;
            det_c[s*10 + ch*5 + 4] = (double)a2;
        }
    }
    vDSP_biquadm_Setup det_setup = vDSP_biquadm_CreateSetup(det_c, 3, 2);

    const int nblk = (int)((N + 511) / 512);
    float *rms_f = malloc(nblk * 4);
    float *rms_b = malloc(nblk * 4);
    int *bn = malloc(nblk * 4);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        bn[b] = (int)n;
        for (size_t i = 0; i < n; i++) { bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1]; }
        const float *ins[2] = { bufL, bufR };
        float *outs[2] = { tmpL, tmpR };
        vDSP_biquadm(det_setup, ins, 1, outs, 1, n);
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(bufL, 1, &eL, n); vDSP_svesq(bufR, 1, &eR, n);
        vDSP_svesq(tmpL, 1, &bL, n); vDSP_svesq(tmpR, 1, &bR, n);
        rms_f[b] = sqrtf((eL + eR) / (float)(2 * n));
        rms_b[b] = sqrtf((bL + bR) / (float)(2 * n));
    }

    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);

    // Sweep (log_mode, smooth_mode, sf_mode)!
    // log_mode: 0=20*log10f, 1=20*log10d, 2=vdbcon, 3=(20/ln10)*logf, 4=(20/l2_10)*log2f, 5=20*(logf/ln10), 6=20*(log2f/l2_10)
    // smooth_mode: 0=fmaf(1-r, d-D, D), 1=r*D+(1-r)*d (no fma), 2=fmaf(r, D, (1-r)*d), 3=fmaf(1-r, d, r*D), 4=D+(1-r)*(d-D) no fma
    // sf_mode: 0=(float)(pow(10, s_db/20)*(double)(1+1e-6f)), 1=(float)pow(10, s_db/20)+1e-6f? no, * (1+1e-6f), 2=pow(10, 0.05*s_db)*(1+1e-6) in double
    const char *lnames[] = {"20*log10f", "20*log10d", "vdbcon   ", "c*logf   ", "c*log2f  ", "20*ln/ln10", "20*l2/l210"};
    const char *snames[] = {"fma(omr,d-D,D)", "r*D+omr*d     ", "fma(r,D,omr*d)", "fma(omr,d,r*D)", "D+omr*(d-D)   "};

    int best_blks = 999999;
    for (int lm = 0; lm < 7; lm++) {
        for (int sm = 0; sm < 5; sm++) {
            float D = 0.0f;
            int tot_diffs = 0, blk_diffs = 0, sil = 0;
            for (int b = 0; b < nblk; b++) {
                size_t pos = (size_t)b * 512;
                size_t n = (size_t)bn[b];
                float x = rms_b[b] / (rms_f[b] + 1e-6f) + 1e-6f;
                float d_blk = 0.0f;
                if (lm == 0) d_blk = 20.0f * log10f(x);
                else if (lm == 1) d_blk = (float)(20.0 * log10((double)x));
                else if (lm == 2) { vDSP_vdbcon(&x, 1, &one, &d_blk, 1, 1, 1); }
                else if (lm == 3) d_blk = (20.0f / logf(10.0f)) * logf(x);
                else if (lm == 4) d_blk = (20.0f / log2f(10.0f)) * log2f(x);
                else if (lm == 5) d_blk = 20.0f * (logf(x) / logf(10.0f));
                else if (lm == 6) d_blk = 20.0f * (log2f(x) / log2f(10.0f));

                float r = expf(-(float)n / (0.1f * 48000.0f));
                float omr = 1.0f - r;
                if (sm == 0) D = fmaf(omr, d_blk - D, D);
                else if (sm == 1) D = r * D + omr * d_blk;
                else if (sm == 2) D = fmaf(r, D, omr * d_blk);
                else if (sm == 3) D = fmaf(omr, d_blk, r * D);
                else if (sm == 4) D = D + omr * (d_blk - D);

                float s_db = 0.5f * (D + 30.0f);
                if (s_db > 0.0f) s_db = 0.0f;
                if (s_db < -5.0f) s_db = -5.0f;
                float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
                float inv_sf = 1.0f / sf;
                int bd = 0;
                for (size_t i = 0; i < n; i++) {
                    for (int ch = 0; ch < 2; ch++) {
                        float u = in2[(pos+i)*2+ch] * sf;
                        if (u > clip) u = clip; else if (u < -clip) u = -clip;
                        float y; vDSP_vpoly(poly, 1, &u, 1, &y, 1, 1, 3);
                        y *= inv_sf;
                        if (f2u(y) != f2u(ref[(pos+i)*2+ch])) bd++;
                    }
                }
                if (bd) { tot_diffs += bd; blk_diffs++; if (b==302||b==954||b==1065) sil++; }
            }
            if (blk_diffs < 75 || sil == 0) {
                printf("lm=%s sm=%s | diffs=%6d | blks=%3d | sil=%d/3\n", lnames[lm], snames[sm], tot_diffs, blk_diffs, sil);
            }
            if (blk_diffs < best_blks) best_blks = blk_diffs;
        }
    }
    printf("Best blk_diffs = %d\n", best_blks);
    return 0;
}
