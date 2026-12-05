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
                c4[base + 0*4 + ch] = secs[s*5 + 0];
                c4[base + 1*4 + ch] = secs[s*5 + 1];
                c4[base + 2*4 + ch] = secs[s*5 + 2];
                c4[base + 3*4 + ch] = secs[s*5 + 3];
                c4[base + 4*4 + ch] = secs[s*5 + 4];
            } else {
                c4[base + 0*4 + ch] = 1.0;
                c4[base + 1*4 + ch] = 0.0;
                c4[base + 2*4 + ch] = 0.0;
                c4[base + 3*4 + ch] = 0.0;
                c4[base + 4*4 + ch] = 0.0;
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
    for (int i = 0; i < 512; i++) ref2[i] = -ref2[i]; /* ch0 phase flip */
    f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/t3_slot5_ref.f32", "rb");
    fread(ref5, 4, 512, f); fclose(f);

    /* Test Proakis/Mitra beta/gamma with FMA on Slot 2 (LP4 @ 2495.068603515625) and Slot 5 (HP4 @ 76.265411376953125? or 2500?) */
    float f_s2 = 2495.068603515625f;
    float f_s5 = 2500.0f;
    /* Check actual ref5[0] to see what f_s5 is! */
    printf("ref2[0..2] = %.9g %.9g %.9g\n", ref2[0], ref2[1], ref2[2]);
    printf("ref5[0..2] = %.9g %.9g %.9g\n", ref5[0], ref5[1], ref5[2]);

    float freqs_s5[2] = {2500.0f, 76.265411376953125f};
    for (int fi = 0; fi < 2; fi++) {
        float f5 = freqs_s5[fi];
        double s2[10], s5[10];
        for (int k = 0; k < 2; k++) {
            float w0 = 2.0f * PIf * f_s2 / 48000.0f;
            float cw = cosf(w0), sw = sinf(w0);
            float sp = (float)sin((2*k + 1) * PId / 8.0);
            float t = sp * sw;
            float beta = 0.5f * fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
            float gamma = (0.5f + beta) * cw;
            float a1 = -2.0f * gamma;
            float a2 = 2.0f * beta;
            float b0 = (0.5f + beta - gamma) * 0.5f;
            s2[k*5+0] = b0; s2[k*5+1] = 2.0f*b0; s2[k*5+2] = b0; s2[k*5+3] = a1; s2[k*5+4] = a2;

            float w5 = 2.0f * PIf * f5 / 48000.0f;
            float cw5 = cosf(w5), sw5 = sinf(w5);
            float beta5 = 0.5f * fmaf(-sp, sw5, 1.0f) / fmaf(sp, sw5, 1.0f);
            float gamma5 = (0.5f + beta5) * cw5;
            float a1_5 = -2.0f * gamma5;
            float a2_5 = 2.0f * beta5;
            float b0_5 = (0.5f + beta5 + gamma5) * 0.5f;
            s5[k*5+0] = b0_5; s5[k*5+1] = -2.0f*b0_5; s5[k*5+2] = b0_5; s5[k*5+3] = a1_5; s5[k*5+4] = a2_5;
            (void)t;
        }
        printf("f5=%.6f -> Slot2 diffs=%d/512, Slot5 diffs=%d/512\n", f5, test_4ch(s2, 2, ref2), test_4ch(s5, 2, ref5));
    }
    return 0;
}
