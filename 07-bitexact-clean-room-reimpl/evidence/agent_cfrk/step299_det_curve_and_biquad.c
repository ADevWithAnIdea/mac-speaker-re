#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void make_sec(double fc, int order, int sidx, int ishp, int cmode, double out[5]) {
    if (cmode == 0) { // PM f32 fma
        float w0 = (float)(2.0 * M_PI * fc / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidx + 1) / (2.0 * order));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b1 = ishp ? (-2.0f * b0) : (2.0f * b0);
        out[0]=b0; out[1]=b1; out[2]=b0; out[3]=a1; out[4]=a2;
    } else if (cmode == 1) { // PM double
        double w0 = 2.0 * M_PI * fc / 48000.0;
        double cw = cos(w0), sw = sin(w0);
        double sp = sin(M_PI * (2 * sidx + 1) / (2.0 * order));
        double a2 = (1.0 - sp * sw) / (1.0 + sp * sw);
        double a1 = -(1.0 + a2) * cw;
        double b0 = ishp ? ((1.0 - a1 + a2) * 0.25) : ((1.0 + a1 + a2) * 0.25);
        double b1 = ishp ? (-2.0 * b0) : (2.0 * b0);
        out[0]=b0; out[1]=b1; out[2]=b0; out[3]=a1; out[4]=a2;
    } else if (cmode == 2) { // PM double cast to float
        double t[5]; make_sec(fc, order, sidx, ishp, 1, t);
        for (int i = 0; i < 5; i++) out[i] = (double)(float)t[i];
    } else { // RBJ bilinear f32
        float w0 = (float)(2.0 * M_PI * fc / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidx + 1) / (2.0 * order));
        float alpha = sw * sp;
        float inva0 = 1.0f / (1.0f + alpha);
        float b0 = (ishp ? (1.0f + cw) : (1.0f - cw)) * 0.5f * inva0;
        float b1 = (ishp ? -(1.0f + cw) : (1.0f - cw)) * inva0;
        float a1 = (-2.0f * cw) * inva0;
        float a2 = (1.0f - alpha) * inva0;
        out[0]=b0; out[1]=b1; out[2]=b0; out[3]=a1; out[4]=a2;
    }
}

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

    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    const int nblk = (int)((N + 511) / 512);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];

    // Part 1: Sweep section order x cmode x biquad_engine
    // 3 sections: A=(7k,4,0,HP), B=(7k,4,1,HP), C=(13k,2,0,LP)
    int perms[6][3] = {{0,1,2},{1,0,2},{2,0,1},{2,1,0},{0,2,1},{1,2,0}};
    double fcs[3] = {7000.0, 7000.0, 13000.0};
    int ords[3] = {4, 4, 2}, idxs[3] = {0, 1, 0}, hps[3] = {1, 1, 0};

    printf("=== Part 1: Section order x coeff mode x engine ===\n");
    for (int cm = 0; cm < 4; cm++) {
        for (int pi = 0; pi < 6; pi++) {
            for (int eng = 0; eng < 2; eng++) { // 0=biquadm(3,2), 1=biquad(3) per ch
                if (cm > 0 && pi > 0 && eng == 1) continue;
                double det_c[30], bq_c[15];
                for (int s = 0; s < 3; s++) {
                    int idx = perms[pi][s];
                    double c5[5];
                    make_sec(fcs[idx], ords[idx], idxs[idx], hps[idx], cm, c5);
                    for (int k = 0; k < 5; k++) {
                        det_c[s*10 + 0*5 + k] = c5[k];
                        det_c[s*10 + 1*5 + k] = c5[k];
                        bq_c[s*5 + k] = c5[k];
                    }
                }
                vDSP_biquadm_Setup ms = (eng == 0) ? vDSP_biquadm_CreateSetup(det_c, 3, 2) : NULL;
                vDSP_biquad_Setup bs_s = (eng == 1) ? vDSP_biquad_CreateSetup(bq_c, 3) : NULL;
                float dL[14] = {0}, dR[14] = {0};

                float D = 0.0f;
                int blks = 0, diffs = 0;
                for (int b = 0; b < nblk; b++) {
                    size_t pos = (size_t)b * 512;
                    size_t n = (pos + 512 <= N) ? 512 : (N - pos);
                    for (size_t i = 0; i < n; i++) { bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1]; }
                    if (eng == 0) {
                        const float *ins[2] = { bufL, bufR }; float *outs[2] = { tmpL, tmpR };
                        vDSP_biquadm(ms, ins, 1, outs, 1, n);
                    } else {
                        vDSP_biquad(bs_s, dL, bufL, 1, tmpL, 1, n);
                        vDSP_biquad(bs_s, dR, bufR, 1, tmpR, 1, n);
                    }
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
                    int bd = 0;
                    for (size_t i = 0; i < n; i++) for (int ch = 0; ch < 2; ch++) {
                        float u = in2[(pos+i)*2+ch] * sf;
                        if (u > clip) u = clip; else if (u < -clip) u = -clip;
                        float y; vDSP_vpoly(poly, 1, &u, 1, &y, 1, 1, 3);
                        y *= inv_sf;
                        if (f2u(y) != f2u(ref[(pos+i)*2+ch])) bd++;
                    }
                    if (bd) { diffs += bd; blks++; }
                }
                if (ms) vDSP_biquadm_DestroySetup(ms);
                if (bs_s) vDSP_biquad_DestroySetup(bs_s);
                if (blks <= 70)
                    printf("  cm=%d perm=%d%d%d eng=%s: diffs=%6d blks=%3d\n",
                           cm, perms[pi][0], perms[pi][1], perms[pi][2], eng?"biquad ":"biquadm", diffs, blks);
            }
        }
    }

    // Part 2: Bin (sf_oracle - exact_pow10) in ULP across s_db in [-5, 0] (0.5 dB bins) on ALL active blocks!
    printf("\n=== Part 2: Exact sf_oracle error vs s_db (all active blocks where |du|<=1) ===\n");
    double det_c[30];
    for (int s = 0; s < 3; s++) {
        double c5[5]; make_sec(fcs[s], ords[s], idxs[s], hps[s], 0, c5);
        for (int k = 0; k < 5; k++) { det_c[s*10+k] = c5[k]; det_c[s*10+5+k] = c5[k]; }
    }
    vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float D = 0.0f;
    double bin_sum[10] = {0}; int bin_cnt[10] = {0}, bin_neg[10] = {0}, bin_pos[10] = {0};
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
        int best_d = 9999, best_du = 0;
        for (int du = -4; du <= 4; du++) {
            float sf = u2f(f2u(sf0) + (uint32_t)du);
            float inv_sf = 1.0f / sf;
            int bd = 0;
            for (size_t i = 0; i < n; i++) for (int ch = 0; ch < 2; ch++) {
                float u = in2[(pos+i)*2+ch] * sf;
                if (u > clip) u = clip; else if (u < -clip) u = -clip;
                float y; vDSP_vpoly(poly, 1, &u, 1, &y, 1, 1, 3);
                y *= inv_sf;
                if (f2u(y) != f2u(ref[(pos+i)*2+ch])) bd++;
            }
            if (bd < best_d) { best_d = bd; best_du = du; }
            if (bd == 0 && du == 0) break;
        }
        if (best_d == 0 && abs(best_du) <= 1) {
            int bi = (int)((s_db + 5.0f) * 2.0f);
            if (bi < 0) bi = 0; if (bi > 9) bi = 9;
            uint32_t u_ex = f2u(sf0) + (uint32_t)best_du;
            double exact_sf = pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f);
            double ulp_sf = ldexp(1.0, ((int)((u_ex >> 23) & 0xff) - 127) - 23);
            double fe = ((double)u2f(u_ex) - exact_sf) / ulp_sf;
            bin_sum[bi] += fe; bin_cnt[bi]++;
            if (best_du < 0) bin_neg[bi]++;
            if (best_du > 0) bin_pos[bi]++;
        }
    }
    for (int bi = 0; bi < 10; bi++) {
        printf("  s_db in [%4.1f, %4.1f): n=%3d | neg=%2d pos=%2d | mean_err=%+.3f ULP\n",
               -5.0 + 0.5*bi, -4.5 + 0.5*bi, bin_cnt[bi], bin_neg[bi], bin_pos[bi],
               bin_cnt[bi] ? bin_sum[bi]/bin_cnt[bi] : 0.0);
    }
    return 0;
}
