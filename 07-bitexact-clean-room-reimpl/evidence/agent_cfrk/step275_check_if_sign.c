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

int main(void) {
    float hf[49], he[25], ho[24], he2[25], ho2[24];
    for (int k = 0; k < 49; k++) hf[k] = (float)OS1_HALF[abs(k - 24)];
    for (int j = 0; j < 25; j++) { he[j] = hf[2*j]; he2[j] = 2.0f * hf[2*j]; }
    for (int j = 0; j < 24; j++) { ho[j] = hf[2*j+1]; ho2[j] = 2.0f * hf[2*j+1]; }

    float x[600] = {0};
    for (int i = 0; i < 512; i++)
        x[24 + i] = (float)(0.2*sin(2*M_PI*1000.0*i/48000.0) + 0.15*sin(2*M_PI*7321.0*i/48000.0) + 0.1*cos(2*M_PI*15111.0*i/48000.0));

    for (int IF = -1; IF <= 1; IF += 2) {
        const float *f = (IF == 1) ? he2 : he2 + 24;
        float y1[512], y4[512], y7[512], y15[512], y16[512], y512[512];
        for (int i = 0; i < 512; i++) vDSP_conv(x + i, 1, f, IF, y1 + i, 1, 1, 25);
        for (int i = 0; i < 512; i += 4) vDSP_conv(x + i, 1, f, IF, y4 + i, 1, 4, 25);
        for (int i = 0; i < 512; i += 7) { int n = i+7<=512?7:512-i; vDSP_conv(x + i, 1, f, IF, y7 + i, 1, n, 25); }
        for (int i = 0; i < 512; i += 15) { int n = i+15<=512?15:512-i; vDSP_conv(x + i, 1, f, IF, y15 + i, 1, n, 25); }
        for (int i = 0; i < 512; i += 16) vDSP_conv(x + i, 1, f, IF, y16 + i, 1, 16, 25);
        vDSP_conv(x, 1, f, IF, y512, 1, 512, 25);
        int d4=0, d7=0, d15=0, d16=0, d512=0;
        for (int i = 0; i < 512; i++) {
            if (f2u(y4[i]) != f2u(y1[i])) d4++;
            if (f2u(y7[i]) != f2u(y1[i])) d7++;
            if (f2u(y15[i]) != f2u(y1[i])) d15++;
            if (f2u(y16[i]) != f2u(y1[i])) d16++;
            if (f2u(y512[i]) != f2u(y1[i])) d512++;
        }
        printf("vDSP_conv(he2, P=25, IF=%+d): bs4=%d bs7=%d bs15=%d bs16=%d bs512=%d\n", IF, d4, d7, d15, d16, d512);
    }
    return 0;
}
