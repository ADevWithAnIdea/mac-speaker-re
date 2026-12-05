#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Test P=12 vs P=16 l0/l2/l4 vs double, with P18_old vs P18_ols vs P18_old+1ulp, on blk 185..192! */
int main(void) {
    /* First check actual oracle seg via Python? Even simpler: let's read seg & ref from disk! */
    FILE *fi = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/lf_b185_in.f32", "rb");
    FILE *fr = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/lf_b185_ref.f32", "rb");
    if (!fi || !fr) { printf("Missing cache\n"); return 1; }
    fseek(fi, 0, SEEK_END); size_t n = (size_t)ftell(fi) / 8; fseek(fi, 0, SEEK_SET);
    float *in2 = malloc(n*8), *ref2 = malloc(n*8);
    fread(in2, 8, n, fi); fread(ref2, 8, n, fr); fclose(fi); fclose(fr);

    float p18_sets[3][12] = {
        { -0.008985052f, 0.016120173f, -0.028804940f, 0.051531751f,
          -0.110726977f, 1.052304268f,  0.148649097f, -0.064348511f,
           0.035940055f,-0.021273397f,  0.011891911f,  0.001849819f },
        { u2f(0xbc1335de), u2f(0x3c840e50), u2f(0xbcebf82b), u2f(0x3d5312e9),
          u2f(0xbde2c4e5), u2f(0x3f86b1e8), u2f(0x3e18377f), u2f(0xbd83c932),
          u2f(0x3d1335e6), u2f(0xbcae4566), u2f(0x3c42d65d), u2f(0x3af277fe) },
        /* P18 refined from step191 P=16 l4 */
        { u2f(0xbc1335df), u2f(0x3c840e4c), u2f(0xbcebf827), u2f(0x3d5312e9),
          u2f(0xbde2c4e5), u2f(0x3f86b1e8), u2f(0x3e18377f), u2f(0xbd83c931),
          u2f(0x3d1335e3), u2f(0xbcae4566), u2f(0x3c42d65d), u2f(0x3af277fe) }
    };
    float p38[12] = {
        u2f(0xbca7c6f5), u2f(0x3d12ab54), u2f(0xbd811474), u2f(0x3de1253c),
        u2f(0xbe5e0894), u2f(0x3f581487), u2f(0x3f00e07b), u2f(0xbe388deb),
        u2f(0x3dc58b24), u2f(0xbd6579a8), u2f(0x3d01e446), u2f(0xbd0159be)
    };

    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    float T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    float w_hs[24]; double sw = 0;
    for (int k=0;k<24;k++) sw += sin(M_PI*(k+1)/25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int k=0;k<24;k++) w_hs[k] = (float)sin(M_PI*(k+1)/25.0) * inv_sw;

    int cfgs[5][2] = {{12,0}, {16,0}, {16,2}, {16,4}, {0,0}}; /* 0,0 = double */
    for (int si = 0; si < 3; si++) {
      for (int ci = 0; ci < 5; ci++) {
        int P = cfgs[ci][0], lz = cfgs[ci][1];
        float phs[4][32] = {{0}};
        for (int m=0;m<12;m++) {
            phs[0][lz+m] = p18_sets[si][11-m];
            phs[1][lz+m] = p38[11-m];
            phs[2][lz+m] = p38[m];
            phs[3][lz+m] = p18_sets[si][m];
        }
        float tp_hist[2][32] = {{0}};
        float lim_del[2][24] = {{0}}; int dpos = 0;
        float g_ring[74]; for (int i=0;i<74;i++) g_ring[i] = 1.0f; int gpos = 0;
        float g_hhist[23]; for (int i=0;i<23;i++) g_hhist[i] = 1.0f;
        int idle = 0;
        int diffs = 0, max_u = 0;
        for (size_t pos = 0; pos < n; pos += 512) {
            float bL[512], bR[512], pk[512];
            int act = 0;
            for (int i=0;i<512;i++) {
                bL[i] = in2[2*(pos+i)]; bR[i] = in2[2*(pos+i)+1];
                float a = fabsf(bL[i]) > fabsf(bR[i]) ? fabsf(bL[i]) : fabsf(bR[i]);
                pk[i] = a; if (a > T_eff) act = 1;
            }
            float *chs[2] = {bL, bR};
            for (int c=0;c<2;c++) {
                float pad[560] = {0}, out[512];
                int hist_len = (P > 0) ? (P - 1) : 11;
                memcpy(pad, tp_hist[c], (size_t)hist_len * 4);
                memcpy(pad + hist_len, chs[c], 512 * 4);
                memcpy(tp_hist[c], pad + 512, (size_t)hist_len * 4);
                for (int p=0;p<4;p++) {
                    if (P > 0) {
                        /* Wait: with lz leading zeros, pad index needs +lz!
                         * Wait: causal conv with lz leading zeros would need FUTURE samples x[i+lz] — impossible in real-time!!
                         * Only lz=0 (trailing zeros, reading past x[i..i-P+1]) is causal!! Wait: let's check BOTH! */
                        vDSP_conv(pad + lz, 1, phs[p] + P - 1, -1, out, 1, 512, (vDSP_Length)P);
                    } else {
                        for (int i=0;i<512;i++) {
                            double s = 0;
                            for (int m=0;m<12;m++) s += (double)phs[p][m] * (double)pad[11 + i - m];
                            out[i] = (float)s;
                        }
                    }
                    for (int i=0;i<512;i++) {
                        float a = fabsf(out[i]);
                        if (a > pk[i]) { pk[i] = a; if (a > T_eff) act = 1; }
                    }
                }
            }
            for (int i=0;i<512;i++) {
                float oL = lim_del[0][dpos], oR = lim_del[1][dpos];
                lim_del[0][dpos] = bL[i]; lim_del[1][dpos] = bR[i];
                if (++dpos == 24) dpos = 0;
                bL[i] = oL; bR[i] = oR;
                if (!act && (fabsf(oL) > T_eff || fabsf(oR) > T_eff)) act = 1;
            }
            if (act || idle < 2) {
                float gbuf[512+23], gsm[512];
                memcpy(gbuf, g_hhist, 23*4);
                for (int i=0;i<512;i++) {
                    float gi = (pk[i] > T_eff) ? (T_eff / pk[i]) : 1.0f;
                    g_ring[gpos] = gi; if (++gpos == 74) gpos = 0;
                    float gm = 1.0f; for (int k=0;k<74;k++) if (g_ring[k] < gm) gm = g_ring[k];
                    gbuf[23 + i] = gm;
                }
                memcpy(g_hhist, gbuf + 512, 23*4);
                vDSP_conv(gbuf, 1, w_hs + 23, -1, gsm, 1, 512, 24);
                float ming = 1.0f;
                for (int i=0;i<512;i++) { if (gsm[i] < ming) ming = gsm[i]; bL[i] *= gsm[i]; bR[i] *= gsm[i]; }
                if (ming < 0.99f) idle = 1; else if (idle < 2) idle++;
            }
            for (int i=0;i<512;i++) {
                uint32_t u1 = f2u(bL[i]), r1 = f2u(ref2[2*(pos+i)]);
                uint32_t u2 = f2u(bR[i]), r2 = f2u(ref2[2*(pos+i)+1]);
                if (u1 != r1) { diffs++; int u = abs((int)u1-(int)r1); if (u > max_u) max_u = u; }
                if (u2 != r2) { diffs++; int u = abs((int)u2-(int)r2); if (u > max_u) max_u = u; }
            }
        }
        printf("set=%d P=%2d lz=%d -> diffs=%3d max_u=%d\n", si, P, lz, diffs, max_u);
      }
    }
    return 0;
}
