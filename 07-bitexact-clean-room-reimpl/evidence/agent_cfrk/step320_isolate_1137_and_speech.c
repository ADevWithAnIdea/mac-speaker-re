#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Check EXACTLY what happened to d_blk and D at blk 1135, 1136, 1137, 1149, 1150, 1162, 1163!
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

    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    const int nblk = (int)((N + 511) / 512);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    float D_l10 = 0.0f, D_vdb = 0.0f, one = 1.0f;

    // Also compute exact oracle D for blk 1130..1168!
    printf(" blk |     d_l10  (hex)     |   d_vdb-l10 |  D_l10 (hex)  | D_vdb-l10 | d_sf_l10 | d_sf_vdb | fma_frac(D_l10)\n");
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
        float x = rb / (rf + 1e-6f) + 1e-6f;
        float d1 = 20.0f * log10f(x);
        float d2 = 0.0f; vDSP_vdbcon(&x, 1, &one, &d2, 1, 1, 1);
        float r = expf(-(float)n / 4800.0f);
        float omr = 1.0f - r;
        double exact_D = (double)D_l10 + (double)omr * ((double)d1 - (double)D_l10);
        D_l10 = fmaf(omr, d1 - D_l10, D_l10);
        D_vdb = fmaf(omr, d2 - D_vdb, D_vdb);

        if ((b >= 1134 && b <= 1152) || (b >= 1160 && b <= 1168) || (b >= 1063 && b <= 1076) || (b >= 204 && b <= 212)) {
            float s1 = 0.5f*(D_l10+30.0f); if(s1>0)s1=0; if(s1<-5)s1=-5;
            float s2 = 0.5f*(D_vdb+30.0f); if(s2>0)s2=0; if(s2<-5)s2=-5;
            float sf1 = (float)(pow(10.0, (double)s1/20.0)*(double)(1.0f+1e-6f));
            float sf2 = (float)(pow(10.0, (double)s2/20.0)*(double)(1.0f+1e-6f));
            int du1=99, du2=99;
            for (int du = -6; du <= 6; du++) {
                float sf = u2f(f2u(sf1) + (uint32_t)du);
                float isf = 1.0f / sf; int bd = 0;
                for (size_t i = 0; i < n; i++) for (int ch = 0; ch < 2; ch++) {
                    float u = in2[(pos+i)*2+ch]*sf; if(u>clip)u=clip; else if(u<-clip)u=-clip;
                    float y; vDSP_vpoly(poly, 1, &u, 1, &y, 1, 1, 3); y *= isf;
                    if (f2u(y) != f2u(ref[(pos+i)*2+ch])) { bd = 1; break; }
                }
                if (bd == 0) { du1 = du; break; }
            }
            du2 = du1 + (int)(f2u(sf1) - f2u(sf2));
            int32_t id1 = (int32_t)(0x80000000u - f2u(d1)), id2 = (int32_t)(0x80000000u - f2u(d2));
            int32_t iD1 = (int32_t)(0x80000000u - f2u(D_l10)), iD2 = (int32_t)(0x80000000u - f2u(D_vdb));
            double ulpD = ldexp(1.0, ((int)((f2u(D_l10)>>23)&0xff) - 127) - 23);
            printf("%4d | %10.5f (0x%08x) | %+11d | 0x%08x | %+9d | %+8d | %+8d | %+.3f\n",
                   b, d1, f2u(d1), id2-id1, f2u(D_l10), iD2-iD1, du1, du2, ((double)D_l10 - exact_D)/ulpD);
        }
    }
    return 0;
}
