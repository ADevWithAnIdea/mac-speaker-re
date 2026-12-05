
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void test_tp_lim(
    int conv_mode,
    const float *p18_k,
    const float *p38_k,
    const float *in2,
    float *out2,
    size_t n_frames,
    size_t block_size
) {
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    const float T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    const int L = 24, H = 74;

    float tp_phases[4][12];
    float tp_phases_fwd[4][12];
    for (int m = 0; m < 12; m++) {
        tp_phases[0][m] = p18_k[11 - m];
        tp_phases[1][m] = p38_k[11 - m];
        tp_phases[2][m] = p38_k[m];
        tp_phases[3][m] = p18_k[m];
    }
    for (int p = 0; p < 4; p++)
        for (int m = 0; m < 12; m++)
            tp_phases_fwd[p][m] = tp_phases[p][11 - m];

    /* 48-tap interleaved FIR (for conv_mode 4,5) */
    float h48[48];
    for (int m = 0; m < 12; m++) {
        h48[4*m + 0] = tp_phases[0][m];
        h48[4*m + 1] = tp_phases[1][m];
        h48[4*m + 2] = tp_phases[2][m];
        h48[4*m + 3] = tp_phases[3][m];
    }

    float w_hs[24];
    double sw = 0.0;
    for (int k = 0; k < L; k++) sw += sin(M_PI * (double)(k + 1) / (double)(L + 1));
    float inv_sw = (float)(1.0 / sw);
    for (int k = 0; k < L; k++) w_hs[k] = (float)sin(M_PI * (double)(k + 1) / (double)(L + 1)) * inv_sw;

    float tp_hist[2][11] = {{0}};
    float lim_delay[2][24] = {{0}};
    int lim_dpos = 0;
    float g_ring[74]; for (int i = 0; i < H; i++) g_ring[i] = 1.0f;
    int g_pos = 0;
    float g_hist[23]; for (int i = 0; i < L - 1; i++) g_hist[i] = 1.0f;
    int idle = 0;

    float *bufL = (float*)malloc(block_size*sizeof(float));
    float *bufR = (float*)malloc(block_size*sizeof(float));
    float *pkb  = (float*)malloc(block_size*sizeof(float));
    float *tp_pad = (float*)malloc((block_size+11)*sizeof(float));
    float *tp_out = (float*)malloc(block_size*sizeof(float));
    float *ghb = (float*)malloc((block_size+L)*sizeof(float));
    float *gsb = (float*)malloc(block_size*sizeof(float));
    float *up4 = (float*)malloc((4*(block_size+11)+48)*sizeof(float));
    float *up4o = (float*)malloc((4*block_size+48)*sizeof(float));

    for (size_t pos = 0; pos < n_frames; pos += block_size) {
        size_t n = (pos + block_size <= n_frames) ? block_size : (n_frames - pos);
        for (size_t i = 0; i < n; i++) {
            bufL[i] = in2[(pos+i)*2];
            bufR[i] = in2[(pos+i)*2+1];
            float al = fabsf(bufL[i]), ar = fabsf(bufR[i]);
            pkb[i] = (al > ar) ? al : ar;
        }
        float *chs[2] = { bufL, bufR };
        for (int c = 0; c < 2; c++) {
            memcpy(tp_pad, tp_hist[c], 11*sizeof(float));
            memcpy(tp_pad + 11, chs[c], n*sizeof(float));
            memcpy(tp_hist[c], tp_pad + n, 11*sizeof(float));
            if (conv_mode == 0) { // vDSP_conv reverse (-1)
                for (int p = 0; p < 4; p++) {
                    vDSP_conv(tp_pad, 1, tp_phases[p] + 11, -1, tp_out, 1, n, 12);
                    for (size_t i = 0; i < n; i++) { float a = fabsf(tp_out[i]); if (a > pkb[i]) pkb[i] = a; }
                }
            } else if (conv_mode == 1) { // vDSP_conv forward (+1) with pre-reversed kernel
                for (int p = 0; p < 4; p++) {
                    vDSP_conv(tp_pad, 1, tp_phases_fwd[p], 1, tp_out, 1, n, 12);
                    for (size_t i = 0; i < n; i++) { float a = fabsf(tp_out[i]); if (a > pkb[i]) pkb[i] = a; }
                }
            } else if (conv_mode == 2) { // scalar FMA m=0..11
                for (int p = 0; p < 4; p++) {
                    for (size_t i = 0; i < n; i++) {
                        float acc = 0.0f;
                        for (int m = 0; m < 12; m++) acc = fmaf(tp_phases[p][m], tp_pad[11+i-m], acc);
                        float a = fabsf(acc); if (a > pkb[i]) pkb[i] = a;
                    }
                }
            } else if (conv_mode == 3) { // scalar FMA m=11..0
                for (int p = 0; p < 4; p++) {
                    for (size_t i = 0; i < n; i++) {
                        float acc = 0.0f;
                        for (int m = 11; m >= 0; m--) acc = fmaf(tp_phases[p][m], tp_pad[11+i-m], acc);
                        float a = fabsf(acc); if (a > pkb[i]) pkb[i] = a;
                    }
                }
            } else if (conv_mode == 4) { // scalar no-FMA m=0..11
                for (int p = 0; p < 4; p++) {
                    for (size_t i = 0; i < n; i++) {
                        float acc = 0.0f;
                        for (int m = 0; m < 12; m++) acc = acc + tp_phases[p][m] * tp_pad[11+i-m];
                        float a = fabsf(acc); if (a > pkb[i]) pkb[i] = a;
                    }
                }
            } else if (conv_mode == 5) { // double dot product
                for (int p = 0; p < 4; p++) {
                    for (size_t i = 0; i < n; i++) {
                        double acc = 0.0;
                        for (int m = 0; m < 12; m++) acc += (double)tp_phases[p][m] * (double)tp_pad[11+i-m];
                        float a = fabsf((float)acc); if (a > pkb[i]) pkb[i] = a;
                    }
                }
            } else if (conv_mode == 6) { // 48-tap 4x zero-stuffed vDSP_conv
                memset(up4, 0, (4*(n+11)+8)*sizeof(float));
                for (size_t i = 0; i < n + 11; i++) up4[4*i + 3] = tp_pad[i];
                vDSP_conv(up4, 1, h48 + 47, -1, up4o, 1, 4*n, 48);
                for (size_t i = 0; i < n; i++) {
                    for (int p = 0; p < 4; p++) {
                        float a = fabsf(up4o[4*i + p]); if (a > pkb[i]) pkb[i] = a;
                    }
                }
            }
        }
        int any_act = 0;
        memcpy(ghb, g_hist, (L-1)*sizeof(float));
        for (size_t i = 0; i < n; i++) {
            float pk = pkb[i];
            float gi = (pk > T_eff) ? (T_eff / pk) : 1.0f;
            g_ring[g_pos++] = gi; if (g_pos == H) g_pos = 0;
            float gm = 1.0f;
            for (int k = 0; k < H; k++) if (g_ring[k] < gm) gm = g_ring[k];
            if (gm < 1.0f) any_act = 1;
            ghb[L-1+i] = gm;
        }
        memcpy(g_hist, ghb + n, (L-1)*sizeof(float));
        int run_c = 1;
        if (any_act) idle = 1; else if (idle >= 2) run_c = 0; else idle++;
        if (run_c) vDSP_conv(ghb, 1, w_hs + L - 1, -1, gsb, 1, n, L);
        for (size_t i = 0; i < n; i++) {
            float oL = lim_delay[0][lim_dpos], oR = lim_delay[1][lim_dpos];
            lim_delay[0][lim_dpos] = bufL[i]; lim_delay[1][lim_dpos] = bufR[i];
            if (++lim_dpos == L) lim_dpos = 0;
            float g = run_c ? gsb[i] : 1.0f;
            out2[(pos+i)*2+0] = oL * g;
            out2[(pos+i)*2+1] = oR * g;
        }
    }
    free(bufL); free(bufR); free(pkb); free(tp_pad); free(tp_out); free(ghb); free(gsb); free(up4); free(up4o);
}
