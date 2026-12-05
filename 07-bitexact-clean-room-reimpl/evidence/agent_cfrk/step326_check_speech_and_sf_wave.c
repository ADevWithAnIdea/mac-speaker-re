#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Check speech_v100_Poff LF sat_only with baseline vs s1_b0_m1, AND inspect sf_oracle wave vs t = 1 + s_db*log2(10)/20!
int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N = 613134;
    float *in2 = malloc(N * 2 * 4), *ref = malloc(N * 2 * 4);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir); FILE *f = fopen(path, "rb"); fread(in2, 4, N * 2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir); f = fopen(path, "rb"); fread(ref, 4, N * 2, f); fclose(f);

    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };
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

    // Collect (s_db, sf_lo, sf_hi) constraints for ALL active blocks where exact sf gives 0 diffs!
    double s_arr[400], lo_arr[400], hi_arr[400];
    int b_arr[400], du_arr[400];
    int na = 0;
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
        if (D <= -40.0f || D >= -30.0f) continue;
        float s_db = 0.5f * (D + 30.0f);
        float sf0 = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
        int best_du = 99;
        for (int du = -2; du <= 2; du++) {
            float sfc = u2f(f2u(sf0)+(uint32_t)du), isfc = 1.0f/sfc;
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
        if (abs(best_du) <= 1) {
            uint32_t uex = f2u(sf0) + (uint32_t)best_du;
            double exact = pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f);
            double ulp = ldexp(1.0, ((int)((uex>>23)&0xff) - 127) - 23);
            double center = ((double)u2f(uex) - exact) / ulp;
            // True value must lie in [center - 0.5, center + 0.5] ULP!
            s_arr[na] = s_db;
            lo_arr[na] = center - 0.5;
            hi_arr[na] = center + 0.5;
            b_arr[na] = b;
            du_arr[na] = best_du;
            na++;
        }
    }
    printf("Collected %d active blocks (all |du|<=1)!\n", na);
    // Print tightest interval [max(lo), min(hi)] in 0.25 dB bins!
    for (int bi = 0; bi < 20; bi++) {
        double a = -5.0 + 0.25 * bi, b = a + 0.25;
        double mlo = -10.0, mhi = 10.0;
        int cnt = 0, flips = 0;
        for (int i = 0; i < na; i++) {
            if (s_arr[i] >= a && s_arr[i] < b) {
                cnt++;
                if (du_arr[i] != 0) flips++;
                if (lo_arr[i] > mlo) mlo = lo_arr[i];
                if (hi_arr[i] < mhi) mhi = hi_arr[i];
            }
        }
        if (cnt > 0)
            printf("  s in [%5.2f, %5.2f) (n=%2d, fl=%2d): feasible err in [%+.3f, %+.3f] ULP\n", a, b, cnt, flips, mlo, mhi);
    }

    // Test classic minimax polynomials for 2^x (x in [-1, 0]) and 10^(s/20) AND check standard exp2/pow10 approximations!
    // Wait: what if sf = 10^(s/20) is computed by a 3rd/4th/5th-order polynomial in s_db, or linear interp LUT?!
    // Check if error is LINEAR on [-5, -4], [-4, -3], etc. OR smooth Chebyshev!
    return 0;
}
