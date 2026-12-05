
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void test_tp_lim_d(
    int mode,
    const double *p18_k,
    const double *p38_k,
    const float *in2,
    float *out2,
    size_t n_frames,
    size_t block_size
) {
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    const float T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    const int L = 24, H = 74;
    double tp_p[4][12];
    float tp_pf[4][12];
    for (int m = 0; m < 12; m++) {
        tp_p[0][m] = p18_k[11 - m];
        tp_p[1][m] = p38_k[11 - m];
        tp_p[2][m] = p38_k[m];
        tp_p[3][m] = p18_k[m];
        for (int p = 0; p < 4; p++) tp_pf[p][m] = (float)tp_p[p][m];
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
    float bufL[512], bufR[512], pkb[512], tp_pad[523], tp_out[512], ghb[536], gsb[512];
    double tp_pad_d[523], tp_out_d[512];

    for (size_t pos = 0; pos < n_frames; pos += block_size) {
        size_t n = (pos + block_size <= n_frames) ? block_size : (n_frames - pos);
        for (size_t i = 0; i < n; i++) {
            bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1];
            float al = fabsf(bufL[i]), ar = fabsf(bufR[i]);
            pkb[i] = (al > ar) ? al : ar;
        }
        float *chs[2] = { bufL, bufR };
        for (int c = 0; c < 2; c++) {
            memcpy(tp_pad, tp_hist[c], 11*sizeof(float));
            memcpy(tp_pad + 11, chs[c], n*sizeof(float));
            memcpy(tp_hist[c], tp_pad + n, 11*sizeof(float));
            if (mode == 0) { // vDSP_convD
                for (size_t i = 0; i < n + 11; i++) tp_pad_d[i] = (double)tp_pad[i];
                for (int p = 0; p < 4; p++) {
                    vDSP_convD(tp_pad_d, 1, tp_p[p] + 11, -1, tp_out_d, 1, n, 12);
                    for (size_t i = 0; i < n; i++) { float a = fabsf((float)tp_out_d[i]); if (a > pkb[i]) pkb[i] = a; }
                }
            } else if (mode == 1) { // vDSP_conv f32
                for (int p = 0; p < 4; p++) {
                    vDSP_conv(tp_pad, 1, tp_pf[p] + 11, -1, tp_out, 1, n, 12);
                    for (size_t i = 0; i < n; i++) { float a = fabsf(tp_out[i]); if (a > pkb[i]) pkb[i] = a; }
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
}
