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
    const float PIf = 3.14159265358979323846f;
    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const float fcs[3] = { 7000.0f, 7000.0f, 13000.0f };

    double det_c[30];
    for (int s = 0; s < 3; s++) {
        float w0_old = (float)(2.0 * M_PI * (double)fcs[s] / 48000.0);
        float w0_new = 2.0f * PIf * fcs[s] / 48000.0f;
        float cw = cosf(w0_new), sw = sinf(w0_new);
        float sp = (float)sin((2 * sidxs[s] + 1) * M_PI / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        // Compare against old
        float cwo = cosf(w0_old), swo = sinf(w0_old);
        float a2o = fmaf(-sp, swo, 1.0f) / fmaf(sp, swo, 1.0f);
        float a1o = -(1.0f + a2o) * cwo;
        float b0o = ishps[s] ? (((1.0f - a1o) + a2o) * 0.25f) : (((1.0f + a2o) + a1o) * 0.25f);
        printf("s=%d: w0_diff=%+d | b0=%+d a1=%+d a2=%+d\n", s,
               (int)(f2u(w0_new)-f2u(w0_old)), (int)(f2u(b0)-f2u(b0o)),
               (int)(f2u(a1)-f2u(a1o)), (int)(f2u(a2)-f2u(a2o)));
        for (int ch = 0; ch < 2; ch++) {
            det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0;
            det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2;
        }
    }

    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N = 613134;
    float *in2 = malloc(N * 2 * 4), *ref = malloc(N * 2 * 4);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir); FILE *f = fopen(path, "rb"); fread(in2, 4, N * 2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir); f = fopen(path, "rb"); fread(ref, 4, N * 2, f); fclose(f);
    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);

    const int nblk = (int)((N + 511) / 512);
    float bufL[512], bufR[512], tmpL[512], tmpR[512], uL[512], uR[512], yL[512], yR[512];
    float D = 0.0f;
    int blks = 0, tot_diffs = 0;
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        for (size_t i = 0; i < n; i++) { bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1]; }
        const float *ins[2] = { bufL, bufR }; float *outs[2] = { tmpL, tmpR };
        vDSP_biquadm(ms, ins, 1, outs, 1, n);
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(bufL, 1, &eL, n); vDSP_svesq(bufR, 1, &eR, n);
        vDSP_svesq(tmpL, 1, &bL, n); vDSP_svesq(tmpR, 1, &bR, n);
        float rf = sqrtf((eL + eR) / (float)(2*n));
        float rb = sqrtf((bL + bR) / (float)(2*n));
        float d = 20.0f * log10f(rb / (rf + 1e-6f) + 1e-6f);
        float r = expf(-(float)n / 4800.0f);
        D = fmaf(1.0f - r, d - D, D);
        float s_db = 0.5f * (D + 30.0f);
        if (s_db > 0.0f) s_db = 0.0f; if (s_db < -5.0f) s_db = -5.0f;
        float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
        float inv_sf = 1.0f / sf;
        for (size_t i = 0; i < n; i++) {
            float ul = bufL[i]*sf; if(ul>clip)ul=clip; else if(ul<-clip)ul=-clip; uL[i]=ul;
            float ur = bufR[i]*sf; if(ur>clip)ur=clip; else if(ur<-clip)ur=-clip; uR[i]=ur;
        }
        vDSP_vpoly(poly, 1, uL, 1, yL, 1, n, 3);
        vDSP_vpoly(poly, 1, uR, 1, yR, 1, n, 3);
        int bd = 0;
        for (size_t i = 0; i < n; i++) {
            if (f2u(yL[i]*inv_sf) != f2u(ref[(pos+i)*2+0])) bd++;
            if (f2u(yR[i]*inv_sf) != f2u(ref[(pos+i)*2+1])) bd++;
        }
        if (bd) { blks++; tot_diffs += bd; printf("  blk %4d: D=%10.5f s_db=%8.5f bd=%4d\n", b, D, s_db, bd); }
    }
    printf("With Tone3 exact w0: diffs=%d blks=%d\n", tot_diffs, blks);
    return 0;
}
