#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static const float TP_P18_0[12] = {
    -0.0089850520f,  0.0161201730f, -0.0288049400f,  0.0515317510f,
    -0.1107269770f,  1.0523042679f,  0.1486490970f, -0.0643485110f,
     0.0359400550f, -0.0212733970f,  0.0118919110f,  0.0018498190f
};

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    float x2[200], xL[100], xR[100];
    snprintf(path, sizeof(path), "%s/tp_loud_in.f32", dir);
    FILE *f = fopen(path, "rb"); fread(x2, 4, 200, f); fclose(f);
    for (int i = 0; i < 100; i++) { xL[i] = x2[2*i]; xR[i] = x2[2*i+1]; }

    float ph0[12], ph3[12];
    for (int m = 0; m < 12; m++) { ph0[m] = TP_P18_0[11 - m]; ph3[m] = TP_P18_0[m]; }

    // Run vDSP_conv(P=12) at bs=1, 4, 16 on xL[0..45] and xR[0..45]
    float padL[128] = {0}, padR[128] = {0};
    memcpy(padL + 11, xL, 100 * 4);
    memcpy(padR + 11, xR, 100 * 4);

    float oL1[64], oL4[64], oL16[64], oR1[64], oR4[64], oR16[64];
    for (int i = 0; i < 64; i++) {
        vDSP_conv(padL + i, 1, ph0 + 11, -1, oL1 + i, 1, 1, 12);
        vDSP_conv(padR + i, 1, ph0 + 11, -1, oR1 + i, 1, 1, 12);
    }
    for (int i = 0; i < 64; i += 4) {
        vDSP_conv(padL + i, 1, ph0 + 11, -1, oL4 + i, 1, 4, 12);
        vDSP_conv(padR + i, 1, ph0 + 11, -1, oR4 + i, 1, 4, 12);
    }
    for (int i = 0; i < 64; i += 16) {
        vDSP_conv(padL + i, 1, ph0 + 11, -1, oL16 + i, 1, 16, 12);
        vDSP_conv(padR + i, 1, ph0 + 11, -1, oR16 + i, 1, 16, 12);
    }
    printf("fr |   p18_L(bs1)   d4 d16 |   p18_R(bs1)   d4 d16\n");
    for (int i = 10; i < 45; i++) {
        printf("%2d | %+.8f %+2d %+3d | %+.8f %+2d %+3d\n",
               i, oL1[i], (int)(f2u(oL4[i])-f2u(oL1[i])), (int)(f2u(oL16[i])-f2u(oL1[i])),
               oR1[i], (int)(f2u(oR4[i])-f2u(oR1[i])), (int)(f2u(oR16[i])-f2u(oR1[i])));
    }
    return 0;
}
