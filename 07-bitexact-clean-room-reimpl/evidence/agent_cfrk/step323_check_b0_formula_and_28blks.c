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
    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };

    printf("Comparing HPF/LPF b0 formulas across the 3 sections:\n");
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0_cur = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b0_grp = ishps[s] ? (((1.0f + a2) - a1) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b0_fac = ishps[s] ? ((1.0f + a2) * (1.0f + cw) * 0.25f) : ((1.0f + a2) * (1.0f - cw) * 0.25f);
        float b0_f2  = ishps[s] ? (0.25f * (1.0f + a2) * (1.0f + cw)) : (0.25f * (1.0f + a2) * (1.0f - cw));
        float b0_fma = ishps[s] ? (fmaf(1.0f + a2, cw, 1.0f + a2) * 0.25f) : (fmaf(-(1.0f + a2), cw, 1.0f + a2) * 0.25f);
        printf("  s=%d: cur=0x%08x | (1+a2)-a1=%+d | (1+a2)*(1+cw)=%+d | fma=%+d\n",
               s, f2u(b0_cur),
               (int)(f2u(b0_grp)-f2u(b0_cur)),
               (int)(f2u(b0_fac)-f2u(b0_cur)),
               (int)(f2u(b0_fma)-f2u(b0_cur)));
        (void)b0_f2;
    }

    // Evaluate each of those formulas + print all remaining differing blocks of the best one!
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N = 613134;
    float *in2 = malloc(N * 2 * 4);
    float *ref = malloc(N * 2 * 4);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir); FILE *f = fopen(path, "rb"); fread(in2, 4, N * 2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir); f = fopen(path, "rb"); fread(ref, 4, N * 2, f); fclose(f);
    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    const int nblk = (int)((N + 511) / 512);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];

    const char *fnames[] = {"cur ((1-a1)+a2)", "grp ((1+a2)-a1)", "fac (1+a2)*(1+/-cw)", "s1_b0_m1_exact"};
    for (int fm = 0; fm < 4; fm++) {
        double det_c[30];
        for (int s = 0; s < 3; s++) {
            float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
            float cw = cosf(w0), sw = sinf(w0);
            float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
            float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
            float a1 = -(1.0f + a2) * cw;
            float b0;
            if (fm == 0) b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
            else if (fm == 1) b0 = ishps[s] ? (((1.0f + a2) - a1) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
            else if (fm == 2) b0 = ishps[s] ? ((1.0f + a2) * (1.0f + cw) * 0.25f) : ((1.0f + a2) * (1.0f - cw) * 0.25f);
            else {
                b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
                if (s == 1) b0 = u2f(f2u(b0) - 1);
            }
            float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
            for (int ch = 0; ch < 2; ch++) {
                det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0;
                det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2;
            }
        }
        vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);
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
            // Use vector vDSP_vpoly just like stage09!
            float uL[512], uR[512], yL[512], yR[512];
            for (size_t i = 0; i < n; i++) {
                float ul = bufL[i] * sf; if(ul>clip)ul=clip; else if(ul<-clip)ul=-clip; uL[i]=ul;
                float ur = bufR[i] * sf; if(ur>clip)ur=clip; else if(ur<-clip)ur=-clip; uR[i]=ur;
            }
            vDSP_vpoly(poly, 1, uL, 1, yL, 1, n, 3);
            vDSP_vpoly(poly, 1, uR, 1, yR, 1, n, 3);
            int bd = 0;
            for (size_t i = 0; i < n; i++) {
                if (f2u(yL[i]*inv_sf) != f2u(ref[(pos+i)*2+0])) bd++;
                if (f2u(yR[i]*inv_sf) != f2u(ref[(pos+i)*2+1])) bd++;
            }
            if (bd) {
                blks++; tot_diffs += bd;
                if (fm == 1 || fm == 2) {
                    // Find best_du for this block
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
                    if (fm == 1) printf("    [grp] blk %4d: D=%10.5f s_db=%8.5f bd=%4d best_du=%+d\n", b, D, s_db, bd, best_du);
                }
            }
        }
        vDSP_biquadm_DestroySetup(ms);
        printf("Formula %-22s: diffs=%6d | blks=%3d\n", fnames[fm], tot_diffs, blks);
    }
    return 0;
}
