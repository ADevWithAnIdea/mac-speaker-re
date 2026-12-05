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
    float *in2 = malloc(N * 2 * 4), *ref = malloc(N * 2 * 4);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir); FILE *f = fopen(path, "rb"); fread(in2, 4, N * 2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir); f = fopen(path, "rb"); fread(ref, 4, N * 2, f); fclose(f);

    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };

    for (int b0_fix = 0; b0_fix < 2; b0_fix++) {
        double det_c[30];
        for (int s = 0; s < 3; s++) {
            float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
            float cw = cosf(w0), sw = sinf(w0);
            float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
            float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
            float a1 = -(1.0f + a2) * cw;
            float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
            if (b0_fix && s == 1) b0 = u2f(f2u(b0) - 1);
            float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
            for (int ch = 0; ch < 2; ch++) {
                det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0;
                det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2;
            }
        }
        vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);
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
            vDSP_biquadm(ms, ins, 1, outs, 1, n);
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
        vDSP_biquadm_DestroySetup(ms);

        float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
        float clip = u2f(0x403dc28f);
        float uL[512], uR[512], yL[512], yR[512];

        const char *mnames[] = {
            "0: s_db + 20*log10f(1+1e-6f) -> double pow(10, t/20)",
            "1: s_db + 20*log10f(1+1e-6f) -> powf(10, t/20)",
            "2: s_db + 20*log10f(1+1e-6f) -> powf(10, t*0.05f)",
            "3: s_db + 20*log10f(1+1e-6f) -> expf(t*(ln10/20))",
            "4: s_db + 20*log10f(1+1e-6f) -> exp2f(t*(l2_10/20))",
            "5: s_db + 20*log10f(1+1e-6f) -> __exp10f(t/20)",
            "6: s_db + 20*log10f(1+1e-6f) -> __exp10f(t*0.05f)",
            "7: s_db + vdbcon(1+1e-6f)    -> powf(10, t/20)",
            "8: s_db + vdbcon(1+1e-6f)    -> double pow(10, t/20)",
            "9: s_db + (float)(20*log10(1.0+1e-6)) -> double pow",
            "10: s_db + 20*log10f(1+1e-6f) -> 1/powf(10, -t/20)",
        };
        float x1 = 1.0f + 1e-6f, one = 1.0f, vdb1 = 0.0f;
        vDSP_vdbcon(&x1, 1, &one, &vdb1, 1, 1, 1);
        float l10_1 = 20.0f * log10f(x1);
        float l10d_1 = (float)(20.0 * log10(1.0 + 1e-6));
        if (b0_fix == 0)
            printf("blk_db(1+1e-6f): log10f=%.10f (0x%08x), vdbcon=%.10f (0x%08x), double=%.10f (0x%08x)\n",
                   l10_1, f2u(l10_1), vdb1, f2u(vdb1), l10d_1, f2u(l10d_1));

        printf("=== b0_fix=%d ===\n", b0_fix);
        for (int m = 0; m < 11; m++) {
            int tot_diffs = 0, blks = 0;
            for (int b = 0; b < nblk; b++) {
                size_t pos = (size_t)b * 512;
                size_t n = (size_t)bn[b];
                float s_db = 0.5f * (D_arr[b] + 30.0f);
                if (s_db > 0.0f) s_db = 0.0f; if (s_db < -5.0f) s_db = -5.0f;
                float t = (m == 7 || m == 8) ? (s_db + vdb1) : (m == 9 ? (s_db + l10d_1) : (s_db + l10_1));
                float sf = 0.0f;
                if (m == 0 || m == 8 || m == 9) sf = (float)pow(10.0, (double)t / 20.0);
                else if (m == 1 || m == 7) sf = powf(10.0f, t / 20.0f);
                else if (m == 2) sf = powf(10.0f, t * 0.05f);
                else if (m == 3) sf = expf(t * (float)(M_LN10 / 20.0));
                else if (m == 4) sf = exp2f(t * (float)(log2(10.0) / 20.0));
                else if (m == 5) sf = __exp10f(t / 20.0f);
                else if (m == 6) sf = __exp10f(t * 0.05f);
                else if (m == 10) sf = 1.0f / powf(10.0f, -t / 20.0f);
                float inv_sf = 1.0f / sf;
                for (size_t i = 0; i < n; i++) {
                    float ul = in2[(pos+i)*2+0]*sf; if(ul>clip)ul=clip; else if(ul<-clip)ul=-clip; uL[i]=ul;
                    float ur = in2[(pos+i)*2+1]*sf; if(ur>clip)ur=clip; else if(ur<-clip)ur=-clip; uR[i]=ur;
                }
                vDSP_vpoly(poly, 1, uL, 1, yL, 1, n, 3);
                vDSP_vpoly(poly, 1, uR, 1, yR, 1, n, 3);
                int bd = 0;
                for (size_t i = 0; i < n; i++) {
                    if (f2u(yL[i]*inv_sf) != f2u(ref[(pos+i)*2+0])) bd++;
                    if (f2u(yR[i]*inv_sf) != f2u(ref[(pos+i)*2+1])) bd++;
                }
                if (bd) { tot_diffs += bd; blks++; }
            }
            printf("  %-55s | diffs=%6d | blks=%3d\n", mnames[m], tot_diffs, blks);
        }
        free(D_arr); free(bn);
    }
    return 0;
}
