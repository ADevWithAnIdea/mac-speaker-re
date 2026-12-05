#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    float rf = expf(-1.0f / 80.0f);
    float bf = 1.0f - rf;
    float gs[4] = {1.0f, 0.1734115183f, 0.09683485329f, 0.05137867481f};

    // Path 1: CreateSetup with dummy general biquad, then SetCoefficientsSingle!
    double dummy[5] = { 0.5, 0.25, 0.125, -0.5, 0.1 };
    float real_f[5] = { bf, 0.0f, 0.0f, -rf, 0.0f };
    vDSP_biquad_Setup s1 = vDSP_biquad_CreateSetup(dummy, 1);
    vDSP_biquad_SetCoefficientsSingle(s1, real_f, 0, 1);

    // Path 2: CreateSetup with double (1-exp, 0, 0, -exp, 0), 2 sections (sec2=identity)
    double c2[10] = { bf, 0, 0, -rf, 0,  1, 0, 0, 0, 0 };
    vDSP_biquad_Setup s2 = vDSP_biquad_CreateSetup(c2, 2);

    // Path 3: CreateSetup with f64 (1-rd, 0, 0, -rd, 0) + SetCoefficientsDouble
    double rd = exp(-1.0 / 80.0);
    double real_d[5] = { 1.0 - rd, 0.0, 0.0, -rd, 0.0 };
    vDSP_biquad_Setup s3 = vDSP_biquad_CreateSetup(dummy, 1);
    vDSP_biquad_SetCoefficientsDouble(s3, real_d, 0, 1);

    vDSP_biquad_Setup setups[3] = {s1, s2, s3};
    const char *names[3] = {"SetCoeffSingle(f32)", "2-section(f32)", "SetCoeffDouble(f64)"};
    for (int si = 0; si < 3; si++) {
        printf("=== %s ===\n", names[si]);
        for (int gi = 0; gi < 4; gi++) {
            float g = gs[gi];
            uint32_t ug = bits(g);
            float x[512], y[512], del[8];
            for (int i = 0; i < 512; i++) x[i] = g;
            for (int i = 0; i < 8; i++) del[i] = g;
            vDSP_biquad(setups[si], del, x, 1, y, 1, 512);
            printf("  g=%.5g: ", g);
            for (int k = 0; k < 16; k++) printf("%+2d ", (int)bits(y[k]) - (int)ug);
            printf("\n");
        }
    }
    return 0;
}
