#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

int main(void) {
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    // Exact LP1 (f0, b0, a1) from libtbq4 (0/512 diffs!):
    double f1[9] = {100, 1000, 2495.068603515625, 4000, 6000, 8000, 12000, 16000, 18000};
    float  t1[9] = {-0.9869949817657471f, -0.876976490020752f, -0.717078447341919f,
                    -0.5773501992225647f, -0.41421353816986084f, -0.2679491639137268f,
                     2.9802322387695312e-08f, 0.2679491937160492f, 0.4142135977745056f};

    for (int m = 0; m < 16; m++) {
        int ex = 0, tot = 0;
        const char *desc = "";
        printf("m=%2d: ", m);
        for (int i = 0; i < 9; i++) {
            float f = (float)f1[i], a1 = 0;
            if (m == 0) {
                desc = "cotf = (float)(1/tan((double)PIf*f/48000)), f32 (1-c)/(1+c)";
                float c = (float)(1.0 / tan((double)PIf * (double)f / 48000.0));
                a1 = (1.0f - c) / (1.0f + c);
            } else if (m == 1) {
                desc = "cotf = (float)(1/tan(PId*f/48000)), f32 (1-c)/(1+c)";
                float c = (float)(1.0 / tan(PId * (double)f / 48000.0));
                a1 = (1.0f - c) / (1.0f + c);
            } else if (m == 2) {
                desc = "cotf = (float)(cos((double)PIf*f/48000)/sin(...)), f32 (1-c)/(1+c)";
                double x = (double)PIf * (double)f / 48000.0;
                float c = (float)(cos(x) / sin(x));
                a1 = (1.0f - c) / (1.0f + c);
            } else if (m == 3) {
                desc = "f32 c = 1.0f / tanf(PIf*f/48000.0f), f32 (1-c)/(1+c)";
                float c = 1.0f / tanf(PIf * f / 48000.0f);
                a1 = (1.0f - c) / (1.0f + c);
            } else if (m == 4) {
                desc = "f32 c = cosf(PIf*f/fs)/sinf(PIf*f/fs), f32 (1-c)/(1+c)";
                float x = PIf * f / 48000.0f;
                float c = cosf(x) / sinf(x);
                a1 = (1.0f - c) / (1.0f + c);
            } else if (m == 5) {
                desc = "f32 a1 = (sinf(x)-cosf(x))/(sinf(x)+cosf(x)), x=PIf*f/fs";
                float x = PIf * f / 48000.0f;
                a1 = (sinf(x) - cosf(x)) / (sinf(x) + cosf(x));
            } else if (m == 6) {
                desc = "f32 a1 = -cosf(w0)/(1+sinf(w0)), w0=2*PIf*f/fs";
                float w0 = 2.0f * PIf * f / 48000.0f;
                a1 = -cosf(w0) / (1.0f + sinf(w0));
            } else if (m == 7) {
                desc = "f32 g = (1+cosf(w0))/sinf(w0), a1 = (1-g)/(1+g), w0=2*PIf*f/fs";
                float w0 = 2.0f * PIf * f / 48000.0f;
                float g = (1.0f + cosf(w0)) / sinf(w0);
                a1 = (1.0f - g) / (1.0f + g);
            } else if (m == 8) {
                desc = "f32 tanf(x - PIf/4), x = PIf*f/fs";
                float x = PIf * f / 48000.0f;
                a1 = tanf(x - PIf * 0.25f);
            } else if (m == 9) {
                desc = "f64 tan((double)(PIf*f/fs) - PId/4)";
                float x = PIf * f / 48000.0f;
                a1 = (float)tan((double)x - PId * 0.25);
            } else if (m == 10) {
                desc = "f32 a1 = (tanf(x) - 1)/(tanf(x) + 1) with x = (float)(PId*f/fs)";
                float x = (float)(PId * (double)f / 48000.0);
                float K = tanf(x);
                a1 = (K - 1.0f) / (K + 1.0f);
            } else if (m == 11) {
                desc = "f32 cot = 1/tanf((float)(PId*f/fs)), (1-c)/(1+c)";
                float c = 1.0f / tanf((float)(PId * (double)f / 48000.0));
                a1 = (1.0f - c) / (1.0f + c);
            } else if (m == 12) {
                desc = "f32 a1 = -(1-tanf(x))/(1+tanf(x)) with x = PIf*(f/48000.0f)";
                float c = (float)(1.0 / tan((double)(PIf * (f / 48000.0f))));
                a1 = (1.0f - c) / (1.0f + c);
            } else if (m == 13) {
                desc = "f32 a1 = (1-g)/(1+g) where g = (float)(1/tan((double)(PIf*f/48000.0f)))";
                float c = (float)(1.0 / tan((double)(PIf * f / 48000.0f)));
                a1 = (1.0f - c) / (1.0f + c);
            } else if (m == 14) {
                desc = "f32 sinf(x)/cosf(x): g = cosf(x)/sinf(x), x = (float)(PId*f/fs)";
                float x = (float)(PId * (double)f / 48000.0);
                float c = cosf(x) / sinf(x);
                a1 = (1.0f - c) / (1.0f + c);
            } else {
                desc = "f32 a1 = (f32)(1 - c) / (f32)(1 + c), c = (f32)tan(PId/2 - (double)PIf*f/fs)";
                float c = (float)tan(PId*0.5 - (double)PIf*(double)f/48000.0);
                a1 = (1.0f - c) / (1.0f + c);
            }
            int d = ulpd(a1, t1[i]);
            if (d == 0) ex++;
            if (abs(d) < 100) printf("%+3d", d); else printf(" XX");
            tot += (abs(d) < 100 ? abs(d) : 100);
        }
        printf(" | ex=%d/9 tot=%3d | %s\n", ex, tot, desc);
    }
    return 0;
}
