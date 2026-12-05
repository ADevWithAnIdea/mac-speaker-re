#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

static void run2(double c[10], float out[512]) {
    double c4[40];
    for (int s = 0; s < 2; s++)
        for (int ch = 0; ch < 4; ch++)
            for (int k = 0; k < 5; k++)
                c4[s*20 + ch*5 + k] = c[s*5 + k];
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c4, 2, 4);
    float in0[512] = {0}, o1[512], o2[512], o3[512];
    in0[0] = 1.0f;
    const float *ins[4] = { in0, in0, in0, in0 };
    float *outs[4] = { out, o1, o2, o3 };
    vDSP_biquadm(setup, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(setup);
}

void test_lp4_hp4(float f0, int is_hp, const float *ref, const char *label) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f;
    const double PId = 3.14159265358979323846;
    for (int wm = 0; wm < 4; wm++) {
        for (int qm = 0; qm < 3; qm++) {
            for (int nm = 0; nm < 2; nm++) {
                double c[10];
                float w0 = (wm==0)?(2*PIf*(f0/fs)) : (wm==1)?(2*PIf*f0/fs) : (wm==2)?(f0*(2*PIf/fs)) : (float)(2*PId*(double)f0/48000.0);
                float cw = cosf(w0), sw = sinf(w0);
                for (int s = 0; s < 2; s++) {
                    // Q_k = 1 / (2*sin((2*k+1)*pi/8)) = 1 / (2*cos(...))
                    float two_sin = (qm==0) ? (2.0f*sinf((2*s+1)*PIf/8.0f))
                                  : (qm==1) ? (float)(2.0*sin((2*s+1)*PId/8.0))
                                  : (1.0f / (0.5f / sinf((2*s+1)*PIf/8.0f)));
                    float alpha = (qm==2) ? (sw / (2.0f * (0.5f/sinf((2*s+1)*PIf/8.0f)))) : (sw * 0.5f * two_sin);
                    float a0 = 1.0f + alpha;
                    float inv = 1.0f / a0;
                    float b0, b1, b2, a1, a2;
                    if (!is_hp) {
                        float omc = 1.0f - cw;
                        b0 = nm ? (omc*0.5f*inv) : ((omc*0.5f)/a0);
                        b1 = nm ? (omc*inv)      : (omc/a0);
                        b2 = b0;
                    } else {
                        float opc = 1.0f + cw;
                        b0 = nm ? (opc*0.5f*inv) : ((opc*0.5f)/a0);
                        b1 = nm ? (-opc*inv)     : (-opc/a0);
                        b2 = b0;
                    }
                    a1 = nm ? (-2.0f*cw*inv) : (-2.0f*cw/a0);
                    a2 = nm ? ((1.0f - alpha)*inv) : ((1.0f - alpha)/a0);
                    c[s*5+0]=b0; c[s*5+1]=b1; c[s*5+2]=b2; c[s*5+3]=a1; c[s*5+4]=a2;
                }
                float out[512];
                run2(c, out);
                int diffs = 0, maxu = 0;
                for (int i = 0; i < 512; i++) {
                    int u = abs(ulpd(out[i], ref[i]));
                    if (u) diffs++;
                    if (u > maxu) maxu = u;
                }
                if (diffs <= 10) {
                    printf("%s wm=%d qm=%d nm=%d: diffs=%3d/512 max_ulp=%3d\n", label, wm, qm, nm, diffs, maxu);
                }
            }
        }
    }
}
