#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387,  1.72e-20
};

static void scan(const char *label, const float *h, int P) {
    float x[600] = {0};
    for (int i = 0; i < 512; i++)
        x[60 + i] = (float)(0.2*sin(2*M_PI*1000.0*i/48000.0) + 0.15*sin(2*M_PI*7321.0*i/48000.0) + 0.1*cos(2*M_PI*15111.0*i/48000.0));
    float y1[512], y2[512], y4[512], y8[512], y16[512], y512[512];
    for (int i = 0; i < 512; i++) vDSP_conv(x + i, 1, h + P - 1, -1, y1 + i, 1, 1, P);
    for (int i = 0; i < 512; i += 2) vDSP_conv(x + i, 1, h + P - 1, -1, y2 + i, 1, 2, P);
    for (int i = 0; i < 512; i += 4) vDSP_conv(x + i, 1, h + P - 1, -1, y4 + i, 1, 4, P);
    for (int i = 0; i < 512; i += 8) vDSP_conv(x + i, 1, h + P - 1, -1, y8 + i, 1, 8, P);
    for (int i = 0; i < 512; i += 16) vDSP_conv(x + i, 1, h + P - 1, -1, y16 + i, 1, 16, P);
    vDSP_conv(x, 1, h + P - 1, -1, y512, 1, 512, P);
    int d2=0, d4=0, d8_4=0, d16=0, d512_16=0;
    for (int i = 0; i < 512; i++) {
        if (f2u(y2[i]) != f2u(y1[i])) d2++;
        if (f2u(y4[i]) != f2u(y1[i])) d4++;
        if (f2u(y8[i]) != f2u(y4[i])) d8_4++;
        if (f2u(y16[i]) != f2u(y1[i])) d16++;
        if (f2u(y512[i]) != f2u(y16[i])) d512_16++;
    }
    printf("%-22s P=%2d: d2=%3d d4=%3d d8_4=%3d d16=%3d d512_16=%3d\n", label, P, d2, d4, d8_4, d16, d512_16);
}

int main(void) {
    float hf[64] = {0}, he[64] = {0}, ho[64] = {0};
    for (int k = 0; k < 49; k++) hf[k] = (float)OS1_HALF[abs(k - 24)];
    for (int j = 0; j < 25; j++) he[j] = 2.0f * hf[2*j];
    for (int j = 0; j < 24; j++) ho[j] = 2.0f * hf[2*j+1];

    scan("he (exact)", he, 25);
    scan("ho (exact)", ho, 24);
    float ho_pad[32] = {0}; memcpy(ho_pad, ho, 24*4);
    scan("ho + 1 zero", ho_pad, 25);
    float ho_padL[32] = {0}; memcpy(ho_padL+1, ho, 24*4);
    scan("1 zero + ho", ho_padL, 25);
    float he_pad[32] = {0}; memcpy(he_pad, he, 25*4);
    for (int P = 26; P <= 32; P++) scan("he + zeros", he_pad, P);
    float he_padL[32] = {0}; memcpy(he_padL+1, he, 25*4);
    scan("1 zero + he", he_padL, 26);
    float he_padL2[32] = {0}; memcpy(he_padL2+2, he, 25*4);
    scan("2 zeros + he", he_padL2, 27);
    float he_padL3[32] = {0}; memcpy(he_padL3+3, he, 25*4);
    scan("3 zeros + he", he_padL3, 28);
    // Also test symmetric 25-tap with non-tiny edges
    float h25[25]; for (int j = 0; j < 25; j++) h25[j] = (float)OS1_HALF[abs(j - 12)];
    scan("h25 nonzero edges", h25, 25);
    // Also test hf padded to 50..56
    for (int P = 49; P <= 56; P++) scan("hf + zeros", hf, P);
    return 0;
}
