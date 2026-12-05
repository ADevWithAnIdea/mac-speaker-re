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

    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    const int nblk = (int)((N + 511) / 512);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    float D1 = 0.0f, D2 = 0.0f, one = 1.0f;

    printf(" blk |    D_log10f | dU(vdb-l10) |     s_db | d_sf(oracle-ours) | exact_sf_hex | s_db_err_to_sf\n");
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        for (size_t i = 0; i < n; i++) { bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1]; }
        const float *ins[2] = { bufL, bufR };
        float *outs[2] = { tmpL, tmpR };
        vDSP_biquadm(det_setup, ins, 1, outs, 1, n);
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(bufL, 1, &eL, n); vDSP_svesq(bufR, 1, &eR, n);
        vDSP_svesq(tmpL, 1, &bL, n); vDSP_svesq(tmpR, 1, &bR, n);
        float rf = sqrtf((eL + eR) / (float)(2 * n));
        float rb = sqrtf((bL + bR) / (float)(2 * n));
        float x = rb / (rf + 1e-6f) + 1e-6f;
        float d1 = 20.0f * log10f(x);
        float d2 = 0.0f; vDSP_vdbcon(&x, 1, &one, &d2, 1, 1, 1);
        float r = expf(-(float)n / (0.1f * 48000.0f));
        float omr = 1.0f - r;
        D1 = fmaf(omr, d1 - D1, D1);
        D2 = fmaf(omr, d2 - D2, D2);

        float s_db = 0.5f * (D1 + 30.0f);
        if (s_db > 0.0f) s_db = 0.0f;
        if (s_db < -5.0f) s_db = -5.0f;
        float sf_ours = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));

        // Find exact sf (within +/- 8 ULP of sf_ours) that gives 0 diffs on this block
        int best_d = 9999, best_du = 0;
        for (int du = -8; du <= 8; du++) {
            float sf = u2f(f2u(sf_ours) + (uint32_t)du);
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
            if (bd < best_d) { best_d = bd; best_du = du; }
            if (bd == 0 && du == 0) break;
        }
        // Check if du=0 failed
        float inv0 = 1.0f / sf_ours;
        int bd0 = 0;
        for (size_t i = 0; i < n; i++) {
            for (int ch = 0; ch < 2; ch++) {
                float u = in2[(pos+i)*2+ch] * sf_ours;
                if (u > clip) u = clip; else if (u < -clip) u = -clip;
                float y; vDSP_vpoly(poly, 1, &u, 1, &y, 1, 1, 3);
                y *= inv0;
                if (f2u(y) != f2u(ref[(pos+i)*2+ch])) bd0++;
            }
        }
        if (bd0 > 0) {
            uint32_t u_ex = f2u(sf_ours) + (uint32_t)best_du;
            float sf_ex = u2f(u_ex);
            double exact_sf = pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f);
            double ulp_sf = ldexp(1.0, ((int)((u_ex >> 23) & 0xff) - 127) - 23);
            double frac_err = ((double)sf_ex - exact_sf) / ulp_sf;
            int du_D = (int)(f2u(D1) - f2u(D2)); // since D < 0, larger uint = more negative!
            // Note: for negative floats, D2 - D1 in signed ULP:
            int32_t i1 = (int32_t)(0x80000000u - f2u(D1));
            int32_t i2 = (int32_t)(0x80000000u - f2u(D2));
            printf("%4d | %11.6f | %+11d | %8.5f | %+3d (bd0=%4d,ex=%d) | 0x%08x   | %+.3f ULP\n",
                   b, D1, i2 - i1, s_db, best_du, bd0, best_d, u_ex, frac_err);
        }
    }
    return 0;
}
