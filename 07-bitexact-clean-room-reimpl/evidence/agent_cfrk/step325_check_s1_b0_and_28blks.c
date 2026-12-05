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
    // 1. Check exact float32/double formulas for s=0,1,2 b0!
    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };
    for (int s = 0; s < 3; s++) {
        double w0d = 2.0 * M_PI * fcs[s] / 48000.0;
        float w0 = (float)w0d;
        float cw = cosf(w0), sw = sinf(w0);
        float sp_d = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float sp_f = sinf((float)M_PI * (float)(2 * sidxs[s] + 1) / (float)(2 * orders[s]));
        float a2 = fmaf(-sp_d, sw, 1.0f) / fmaf(sp_d, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0_cur = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        // Check double b0 from exact double PM!
        double cwd = cos(w0d), swd = sin(w0d), spd = sin(M_PI * (2*sidxs[s]+1) / (2.0*orders[s]));
        double a2d = (1.0 - spd*swd) / (1.0 + spd*swd);
        double a1d = -(1.0 + a2d) * cwd;
        double b0d = ishps[s] ? ((1.0 - a1d + a2d) * 0.25) : ((1.0 + a1d + a2d) * 0.25);
        // Check double b0 from float a1, a2!
        float b0_from_d = (float)(ishps[s] ? ((1.0 - (double)a1 + (double)a2) * 0.25) : ((1.0 + (double)a1 + (double)a2) * 0.25));
        // Check sp_f
        float a2_spf = fmaf(-sp_f, sw, 1.0f) / fmaf(sp_f, sw, 1.0f);
        float a1_spf = -(1.0f + a2_spf) * cw;
        float b0_spf = ishps[s] ? (((1.0f - a1_spf) + a2_spf) * 0.25f) : (((1.0f + a2_spf) + a1_spf) * 0.25f);
        // Check 0.25f*(1.0f - a1) + 0.25f*a2
        float b0_split = ishps[s] ? (0.25f * (1.0f - a1) + 0.25f * a2) : (0.25f * (1.0f + a1) + 0.25f * a2);
        float b0_s2    = ishps[s] ? ((0.25f - 0.25f * a1) + 0.25f * a2) : ((0.25f + 0.25f * a1) + 0.25f * a2);
        // Check b0_cur exact double value
        double b0_exact_from_f = ishps[s] ? ((1.0 - (double)a1 + (double)a2) * 0.25) : ((1.0 + (double)a1 + (double)a2) * 0.25);
        printf("s=%d: cur=0x%08x (%.10f) exact_from_f=%.10f | b0_from_d=%+d | b0d_f32=%+d | sp_f=%+d | split=%+d | s2=%+d\n",
               s, f2u(b0_cur), b0_cur, b0_exact_from_f,
               (int)(f2u(b0_from_d)-f2u(b0_cur)),
               (int)(f2u((float)b0d)-f2u(b0_cur)),
               (int)(f2u(b0_spf)-f2u(b0_cur)),
               (int)(f2u(b0_split)-f2u(b0_cur)),
               (int)(f2u(b0_s2)-f2u(b0_cur)));
        printf("     a1_cur=0x%08x a1d_f32=0x%08x (%+d) | a2_cur=0x%08x a2d_f32=0x%08x (%+d) | sp_d=0x%08x sp_f=0x%08x\n",
               f2u(a1), f2u((float)a1d), (int)(f2u((float)a1d)-f2u(a1)),
               f2u(a2), f2u((float)a2d), (int)(f2u((float)a2d)-f2u(a2)),
               f2u(sp_d), f2u(sp_f));
    }

    // 2. Print ALL 28 remaining blocks with s1_b0_m1!
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N = 613134;
    float *in2 = malloc(N * 2 * 4), *ref = malloc(N * 2 * 4);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir); FILE *f = fopen(path, "rb"); fread(in2, 4, N * 2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir); f = fopen(path, "rb"); fread(ref, 4, N * 2, f); fclose(f);

    double det_c[30];
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        if (s == 1) b0 = u2f(f2u(b0) - 1);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int ch = 0; ch < 2; ch++) {
            det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0;
            det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2;
        }
    }
    vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    const int nblk = (int)((N + 511) / 512);
    float bufL[512], bufR[512], tmpL[512], tmpR[512], uL[512], uR[512], yL[512], yR[512];
    float D = 0.0f;
    printf("\n=== All 28 remaining blocks with s1_b0_m1 ===\n");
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
        float r = expf(-(float)n / 48000.0f * 10.0f); // same -n/4800
        r = expf(-(float)n / 4800.0f);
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
        if (bd) {
            int best_du = 99;
            for (int du = -4; du <= 4; du++) {
                float sfc = u2f(f2u(sf)+(uint32_t)du), isfc = 1.0f/sfc;
                for (size_t i = 0; i < n; i++) {
                    float ul = bufL[i]*sfc; if(ul>clip)ul=clip; else if(ul<-clip)ul=-clip; uL[i]=ul;
                    float ur = bufR[i]*sfc; if(ur>clip)ur=clip; else if(ur<-clip)ur=-clip; uR[i]=ur;
                }
                vDSP_vpoly(poly, 1, uL, 1, yL, 1, n, 3);
                vDSP_vpoly(poly, 1, uR, 1, yR, 1, n, 3);
                int c2 = 0;
                for (size_t i = 0; i < n; i++) {
                    if (f2u(yL[i]*isfc) != f2u(ref[(pos+i)*2+0])) { c2=1; break; }
                    if (f2u(yR[i]*isfc) != f2u(ref[(pos+i)*2+1])) { c2=1; break; }
                }
                if (c2 == 0) { best_du = du; break; }
            }
            printf("  blk %4d: D=%10.5f s_db=%8.5f bd=%4d best_du=%+d\n", b, D, s_db, bd, best_du);
        }
    }
    return 0;
}
