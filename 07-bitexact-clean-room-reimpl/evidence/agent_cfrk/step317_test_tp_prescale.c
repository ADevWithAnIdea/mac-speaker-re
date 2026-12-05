#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static const float TP_P18_0[12] = {
    -0.0089850520f,  0.0161201730f, -0.0288049400f,  0.0515317510f,
    -0.1107269770f,  1.0523042679f,  0.1486490970f, -0.0643485110f,
     0.0359400550f, -0.0212733970f,  0.0118919110f,  0.0018498190f
};
static const float TP_P38_0[12] = {
    -0.0204806120f,  0.0358079229f, -0.0630272933f,  0.1099342965f,
    -0.2168296041f,  0.8440631978f,  0.5034253087f, -0.1802288757f,
     0.0964567931f, -0.0560242219f,  0.0317118381f, -0.0315797272f
};

int main(void) {
    // Check tp_batch_p18.bin or run quick solo-impulse test in python? No, test Option B on tp_loud first!
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N = 16384;
    float *in2 = malloc(N*8), *ref2 = malloc(N*8);
    snprintf(path, sizeof(path), "%s/tp_loud_in.f32", dir); FILE *f = fopen(path, "rb"); fread(in2, 4, N*2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/tp_loud_ref.f32", dir); f = fopen(path, "rb"); fread(ref2, 4, N*2, f); fclose(f);

    double sw = 0.0;
    for (int i = 0; i < 24; i++) sw += sin(M_PI * (i + 1) / 25.0);
    float inv_sw = (float)(1.0 / sw), whs[24];
    for (int i = 0; i < 24; i++) whs[i] = (float)sin(M_PI * (i + 1) / 25.0) * inv_sw;
    float T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u2f(0x3f7fffd9u));
    float inv_T = 1.0f / T_eff;
    float sum18 = 0.0f; for (int i = 0; i < 12; i++) sum18 += TP_P18_0[i];

    const char *mnames[] = {
        "0: base vDSP_conv(x, h)",
        "1: vDSP_conv(x * (1/T_eff), h) -> 1/pk",
        "2: vDSP_conv(x / T_eff, h) -> 1/pk",
        "3: vDSP_conv(x, h/sum18) * sum18",
        "4: vDSP_conv(x, h) * 1.0 (padded P=13 R)",
        "5: vDSP_conv(x, h) * 1.0 (padded P=13 L)",
        "6: vDSP_conv(x, h) * 1.0 (padded P=14 R)",
        "7: vDSP_conv(x, h) * 1.0 (padded P=16 R)",
    };

    for (int mode = 0; mode < 8; mode++) {
        float ph[4][16] = {{0}};
        int P = 12;
        if (mode == 4 || mode == 5) P = 13;
        else if (mode == 6) P = 14;
        else if (mode == 7) P = 16;
        for (int m = 0; m < 12; m++) {
            float s = (mode == 3) ? (1.0f / sum18) : 1.0f;
            int off = (mode == 5) ? 1 : 0;
            ph[0][off + m] = TP_P18_0[11 - m] * s;
            ph[1][off + m] = TP_P38_0[11 - m] * s;
            ph[2][off + m] = TP_P38_0[m] * s;
            ph[3][off + m] = TP_P18_0[m] * s;
        }
        float tp_hist[2][16] = {{0}}, lim_delay[2][24] = {{0}};
        int dpos = 0, gpos = 0, lim_idle = 0;
        float gring[74], ghh[23];
        for (int i = 0; i < 74; i++) gring[i] = 1.0f;
        for (int i = 0; i < 23; i++) ghh[i] = 1.0f;
        float bufL[512], bufR[512], pkbuf[512], tp_pad[512 + 16], tp_out[512], gh[512 + 23], gsm[512];
        int diffs = 0; double sse = 0, sig = 0;
        for (size_t pos = 0; pos < N; pos += 512) {
            size_t n = (pos + 512 <= N) ? 512 : (N - pos);
            for (size_t i = 0; i < n; i++) {
                bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1];
                pkbuf[i] = fmaxf(fabsf(bufL[i]), fabsf(bufR[i]));
                if (mode == 1) pkbuf[i] *= inv_T;
                else if (mode == 2) pkbuf[i] /= T_eff;
            }
            float *chs[2] = { bufL, bufR };
            for (int c = 0; c < 2; c++) {
                memcpy(tp_pad, tp_hist[c], (P - 1) * 4);
                for (size_t i = 0; i < n; i++) {
                    float v = chs[c][i];
                    if (mode == 1) v *= inv_T;
                    else if (mode == 2) v /= T_eff;
                    tp_pad[P - 1 + i] = v;
                }
                memcpy(tp_hist[c], tp_pad + n, (P - 1) * 4);
                int pad_shift = (mode == 4 || mode == 6 || mode == 7) ? (P - 12) : 0;
                // Wait: if ph[p][0..11] has P-12 trailing zeros at [12..P-1], then with ph+P-1,-1:
                // p=0 is ph[P-1]=0, ..., p=P-12 is ph[11]! So tp_pad needs P-12 zeros BEFORE history!
                for (int p = 0; p < 4; p++) {
                    vDSP_conv(tp_pad, 1, ph[p] + P - 1, -1, tp_out, 1, n, P);
                    for (size_t i = 0; i < n; i++) {
                        float a = fabsf(tp_out[i]);
                        if (mode == 3) a *= sum18;
                        if (a > pkbuf[i]) pkbuf[i] = a;
                    }
                }
                (void)pad_shift;
            }
            for (size_t i = 0; i < n; i++) {
                float oL = lim_delay[0][dpos], oR = lim_delay[1][dpos];
                lim_delay[0][dpos] = bufL[i]; lim_delay[1][dpos] = bufR[i];
                if (++dpos == 24) dpos = 0;
                bufL[i] = oL; bufR[i] = oR;
            }
            memcpy(gh, ghh, 23 * 4);
            for (size_t i = 0; i < n; i++) {
                float pk = pkbuf[i], gi;
                if (mode == 1 || mode == 2) gi = (pk > 1.0f) ? (1.0f / pk) : 1.0f;
                else gi = (pk > T_eff) ? (T_eff / pk) : 1.0f;
                gring[gpos] = gi; if (++gpos == 74) gpos = 0;
                float gm = 1.0f; for (int k = 0; k < 74; k++) if (gring[k] < gm) gm = gring[k];
                gh[23 + i] = gm;
            }
            memcpy(ghh, gh + n, 23 * 4);
            vDSP_conv(gh, 1, whs + 23, -1, gsm, 1, n, 24);
            for (size_t i = 0; i < n; i++) {
                bufL[i] *= gsm[i]; bufR[i] *= gsm[i];
                float rL = ref2[(pos+i)*2], rR = ref2[(pos+i)*2+1];
                if (f2u(bufL[i]) != f2u(rL)) diffs++;
                if (f2u(bufR[i]) != f2u(rR)) diffs++;
                double eL = bufL[i]-rL, eR = bufR[i]-rR;
                sse += eL*eL + eR*eR; sig += (double)rL*rL + (double)rR*rR;
            }
        }
        printf("%-42s | diffs=%5d/32768 | SNR=%.2f dB\n", mnames[mode], diffs, 10*log10(sig/sse));
    }
    return 0;
}
