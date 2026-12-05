#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int test_4ch(const double *secs, int nsec, const float *ref) {
    double c4[64 * 20];
    for (int s = 0; s < nsec; s++) {
        for (int ch = 0; ch < 4; ch++) {
            int base = s * 20;
            if (ch == 0) {
                for (int j = 0; j < 5; j++) c4[base + ch*5 + j] = secs[s*5 + j];
            } else {
                c4[base + ch*5 + 0] = 1.0;
                for (int j = 1; j < 5; j++) c4[base + ch*5 + j] = 0.0;
            }
        }
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)nsec, 4);
    float in0[512] = {0}, in1[512] = {0}, out0[512], out1[512];
    in0[0] = 1.0f;
    const float *ins[4] = {in0, in1, in1, in1};
    float *outs[4] = {out0, out1, out1, out1};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
    int diffs = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &out0[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) diffs++;
    }
    return diffs;
}

int main(void) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    float ref2[512], ref5[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/t3_slot2_ref.f32", "rb");
    fread(ref2, 4, 512, f); fclose(f);
    for (int i = 0; i < 512; i++) ref2[i] = -ref2[i];
    f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/t3_slot5_ref.f32", "rb");
    fread(ref5, 4, 512, f); fclose(f);

    float f_s2 = 2495.068603515625f;
    float f_s5 = 2500.0f;

    for (int bmode = 0; bmode < 4; bmode++) {
        for (int fmam = 0; fmam < 4; fmam++) {
            double s2[10], s5[10];
            for (int k = 0; k < 2; k++) {
                float sp = (float)sin((2*k + 1) * PId / 8.0);
                for (int is_hp = 0; is_hp < 2; is_hp++) {
                    float f0 = is_hp ? f_s5 : f_s2;
                    float w0 = 2.0f * PIf * f0 / 48000.0f;
                    float cw = cosf(w0), sw = sinf(w0);
                    float a2, a1, beta, gamma;
                    if (fmam == 0) {
                        /* fmaf(sp, sw, 1) and fmaf(-sp, sw, 1) */
                        a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
                        a1 = -(1.0f + a2) * cw;
                        beta = 0.5f * a2; gamma = -0.5f * a1;
                    } else if (fmam == 1) {
                        /* non-fma t, fma on 0.5+beta? no, standard fmaf(-sp,sw,1) + beta */
                        beta = 0.5f * fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
                        gamma = (0.5f + beta) * cw;
                        a1 = -2.0f * gamma; a2 = 2.0f * beta;
                    } else if (fmam == 2) {
                        /* non-fma (1-t)/(1+t) */
                        float t = sp * sw;
                        a2 = (1.0f - t) / (1.0f + t);
                        a1 = -(1.0f + a2) * cw;
                        beta = 0.5f * a2; gamma = -0.5f * a1;
                    } else {
                        /* f64 cos/sin -> f32 fma */
                        double w0d = 2.0 * (double)PIf * (double)f0 / 48000.0;
                        cw = (float)cos(w0d); sw = (float)sin(w0d);
                        a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
                        a1 = -(1.0f + a2) * cw;
                        beta = 0.5f * a2; gamma = -0.5f * a1;
                    }
                    float b0;
                    if (bmode == 0) b0 = is_hp ? (((1.0f + a2) - a1) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
                    else if (bmode == 1) b0 = is_hp ? ((0.5f + beta + gamma) * 0.5f) : ((0.5f + beta - gamma) * 0.5f);
                    else if (bmode == 2) b0 = is_hp ? ((1.0f + a2 - a1) * 0.25f) : ((1.0f + a2 + a1) * 0.25f);
                    else b0 = is_hp ? (0.5f * (0.5f + beta + gamma)) : (0.5f * (0.5f + beta - gamma));
                    float b1 = is_hp ? (-2.0f * b0) : (2.0f * b0);
                    double *dst = is_hp ? &s5[k*5] : &s2[k*5];
                    dst[0] = b0; dst[1] = b1; dst[2] = b0; dst[3] = a1; dst[4] = a2;
                }
            }
            int d2 = test_4ch(s2, 2, ref2);
            int d5 = test_4ch(s5, 2, ref5);
            if (d2 == 0 || d5 == 0)
                printf("bmode=%d fmam=%d -> Slot2=%d/512, Slot5=%d/512\n", bmode, fmam, d2, d5);
        }
    }
    return 0;
}
