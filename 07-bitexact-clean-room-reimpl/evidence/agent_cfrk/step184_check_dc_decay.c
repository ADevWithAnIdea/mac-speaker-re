#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static vDSP_biquadm_Setup make_det_setup(int coef_mode) {
    double det_c[30];
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float fcs[3] = {7000.0f, 7000.0f, 13000.0f};
    const int ords[3] = {4, 4, 2}, ks[3] = {0, 1, 0}, ishps[3] = {1, 1, 0};
    for (int s = 0; s < 3; s++) {
        double b0, b1, b2, a1, a2;
        if (coef_mode == 0) {
            float w0 = 2.0f * PIf * fcs[s] / 48000.0f, cw = cosf(w0), sw = sinf(w0);
            float sp = (float)sin((2 * ks[s] + 1) * PId / (2.0 * ords[s]));
            float a2f = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
            float a1f = -(1.0f + a2f) * cw;
            float b0f = ishps[s] ? (((1.0f - a1f) + a2f) * 0.25f) : (((1.0f + a2f) + a1f) * 0.25f);
            float b1f = ishps[s] ? (-2.0f * b0f) : (2.0f * b0f);
            b0 = b0f; b1 = b1f; b2 = b0f; a1 = a1f; a2 = a2f;
        } else {
            double K = tan(PId * fcs[s] / 48000.0), K2 = K*K;
            double c = 2.0 * sin(PId * (2*ks[s]+1) / (2.0*ords[s]));
            double norm = 1.0 / (1.0 + c*K + K2);
            b0 = (ishps[s] ? 1.0 : K2) * norm; b1 = (ishps[s] ? -2.0 : 2.0) * b0; b2 = b0;
            a1 = 2.0 * (K2 - 1.0) * norm; a2 = (1.0 - c*K + K2) * norm;
        }
        for (int c = 0; c < 2; c++) {
            det_c[s*10+c*5+0]=b0; det_c[s*10+c*5+1]=b1; det_c[s*10+c*5+2]=b2;
            det_c[s*10+c*5+3]=a1; det_c[s*10+c*5+4]=a2;
        }
    }
    return vDSP_biquadm_CreateSetup(det_c, 3, 2);
}

int main(void) {
    const uint32_t or64[9] = {0x3f75f619, 0x3f65d0b6, 0x3f56ec2e, 0x3f492c74, 0x3f3c7800, 0x3f30b817, 0x3f25d7f4, 0x3f1bc493, 0x3f126d05};
    const uint32_t or128[4] = {0x3f71a548, 0x3f534014, 0x3f395518, 0x3f2327da};
    const uint32_t or256[2] = {0x3f4b9080, 0x3f1d85cd};
    const uint32_t or512[1] = {0x3f3c5e20};

    float xL[4096], xR[4096], bL[4096], bR[4096];
    for (int i = 0; i < 4096; i++) { xL[i] = 1.0f; xR[i] = 1.0f; }

    for (int cm = 0; cm < 2; cm++) {
        vDSP_biquadm_Setup det = make_det_setup(cm);
        printf("=== coef_mode=%d ===\n", cm);
        int bss[4] = {64, 128, 256, 512};
        int starts[4] = {22, 11, 6, 3};
        int cnts[4] = {9, 4, 2, 1};
        const uint32_t *ors[4] = {or64, or128, or256, or512};
        for (int bi = 0; bi < 4; bi++) {
            int bs = bss[bi];
            vDSP_biquadm_ResetState(det);
            float Df = 0.0f;
            printf("  bs=%3d: ", bs);
            for (int b = 0; b < 4096 / bs; b++) {
                const float *ins[2] = {xL + b*bs, xR + b*bs};
                float *outs[2] = {bL + b*bs, bR + b*bs};
                vDSP_biquadm(det, ins, 1, outs, 1, (vDSP_Length)bs);
                float eL=0, eR=0, pL=0, pR=0;
                vDSP_svesq(ins[0],1,&eL,bs); vDSP_svesq(ins[1],1,&eR,bs);
                vDSP_svesq(outs[0],1,&pL,bs); vDSP_svesq(outs[1],1,&pR,bs);
                float rf = sqrtf((eL+eR)/(float)(2*bs)), rb = sqrtf((pL+pR)/(float)(2*bs));
                float rat = rb / (rf + 1e-6f) + 1e-6f, one = 1.0f, d_f = 0;
                vDSP_vdbcon(&rat, 1, &one, &d_f, 1, 1, 1);
                float r = expf(-(float)bs / 4800.0f);
                Df = fmaf(1.0f - r, d_f - Df, Df);
                if (b >= starts[bi] && b < starts[bi] + cnts[bi]) {
                    float s_db = 0.5f * (Df + 30.0f);
                    float sf = powf(10.0f, s_db / 20.0f) * (1.0f + 1e-6f);
                    int du = (int)f2u(sf) - (int)ors[bi][b - starts[bi]];
                    printf("b%d:%+d(rb=%.2e) ", b, du, rb);
                }
            }
            printf("\n");
        }
        vDSP_biquadm_DestroySetup(det);
    }
    return 0;
}
