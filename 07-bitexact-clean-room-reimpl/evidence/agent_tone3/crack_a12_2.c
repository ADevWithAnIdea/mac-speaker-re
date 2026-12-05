#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

typedef struct { int slot; float f0, Q, g; float a1, a2; } S;
static const S SLOTS[20] = {
    {  0,   278.9331970214844f,  2.200000047683716f,  1.899999976158142f, -1.983909845f, 0.985233068f },
    {  1,  1124.0723876953125f,  1.9751181602478027f, 4.457756042480469f, -1.922992945f, 0.943993211f },
    {  3,  1788.0f,              2.0f,                5.0f,               -1.863779426f, 0.915984452f },
    {  4,   991.2008056640625f,  3.0f,                3.2192158699035645f,-1.948192000f, 0.964704514f },
    {  9,  6000.00390625f,       3.0f,                3.0f,               -1.276517391f, 0.802296638f },
    { 11, 12368.2119140625f,     3.0f,                4.190000057220459f,  0.055416234f, 0.654418468f },
    { 13,  2307.24560546875f,    3.0f,                1.7200000286102295f,-1.826332092f, 0.912851155f },
    { 14,  3000.0f,              2.4561920166015625f, 2.0f,               -1.725300312f, 0.867192507f },
    { 15,  3978.03466796875f,    3.0f,                3.769963026046753f, -1.622209311f, 0.869607747f },
    { 17,   918.4442138671875f,  2.0f,                4.565900802612305f, -1.940725565f, 0.954833508f },
    { 18,  7698.33984375f,       1.399999976158142f,  4.31573486328125f,  -0.856583536f, 0.570379019f },
    { 19,   202.0f,              1.2000000476837158f, 3.0999999046325684f,-1.981042624f, 0.981735349f },
    { 20,   555.0f,              2.5f,                6.0f,               -1.974415779f, 0.979637444f },
    { 21,   874.596923828125f,   2.0f,                0.9018499851226807f,-1.934360981f, 0.947104037f },
    { 22,  2306.484130859375f,   7.880000114440918f,  4.874906063079834f, -1.882307529f, 0.971475303f },
    { 25,  1167.4461669921875f,  4.0f,                2.0f,               -1.943607569f, 0.966523290f },
    { 26,  8945.30859375f,       5.078359127044678f,  1.392557978630066f, -0.708001494f, 0.808308005f },
    { 27,  5500.0f,              4.0f,                2.5f,               -1.396093726f, 0.855676949f },
    { 28,   950.0f,              3.0f,                3.5f,               -1.951494694f, 0.966680169f },
    { 29,   360.0f,              1.0f,                2.0f,               -1.956696272f, 0.958870530f },
};

int main(void) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f, T = 1.0f/48000.0f;
    for (int mode = 0; mode < 12; mode++) {
        int ex1 = 0, ex2 = 0, tot = 0;
        for (int i = 0; i < 20; i++) {
            float f0 = SLOTS[i].f0, Q = SLOTS[i].Q, g = SLOTS[i].g;
            float G = powf(10.0f, g/20.0f), A = sqrtf(G);
            float a1, a2;
            if (mode == 0) { // s-plane rad/s * T
                float W0 = 2*PIf*f0;
                float sig = W0 / (2*Q*A);
                float wd = sqrtf(W0*W0 - sig*sig);
                a1 = -2*expf(-sig*T)*cosf(wd*T);
                a2 = expf(-2*sig*T);
            } else if (mode == 1) { // s-plane rad/s / fs
                float W0 = 2*PIf*f0;
                float sig = W0 / (2*Q*A);
                float wd = sqrtf(W0*W0 - sig*sig);
                a1 = -2*expf(-sig/fs)*cosf(wd/fs);
                a2 = expf(-2*sig/fs);
            } else if (mode == 2) { // Hz: B = f0/(Q*A), sig_hz = B/2, wd_hz = sqrt(f0^2 - sig_hz^2)
                float sig = f0 / (2*Q*A);
                float wd = sqrtf(f0*f0 - sig*sig);
                float k = 2*PIf/fs;
                a1 = -2*expf(-sig*k)*cosf(wd*k);
                a2 = expf(-2*sig*k);
            } else if (mode == 3) { // Hz with 2*PIf * (.../fs)
                float sig = f0 / (2*Q*A);
                float wd = sqrtf(f0*f0 - sig*sig);
                a1 = -2*expf(-2*PIf*sig/fs)*cosf(2*PIf*wd/fs);
                a2 = expf(-4*PIf*sig/fs);
            } else if (mode == 4) { // f0/fs normalized!
                float fn = f0 / fs;
                float sig = fn / (2*Q*A);
                float wd = sqrtf(fn*fn - sig*sig);
                a1 = -2*expf(-2*PIf*sig)*cosf(2*PIf*wd);
                a2 = expf(-4*PIf*sig);
            } else if (mode == 5) { // double W0, float exp/cos?
                double Gd = pow(10.0, g/20.0), Ad = sqrt(Gd);
                double w0 = 2*M_PI*(f0/48000.0), sig = w0/(2*Q*Ad), wd = sqrt(w0*w0 - sig*sig);
                a1 = -2.0f * expf(-(float)sig) * cosf((float)wd);
                a2 = expf(-(float)(2*sig));
            } else if (mode == 6) { // double exp/cos, float w0/sig/wd!
                float w0 = 2*PIf*(f0/fs);
                float sig = w0 / (2*Q*A);
                float wd = sqrtf(w0*w0 - sig*sig);
                a1 = (float)(-2.0 * exp(-(double)sig) * cos((double)wd));
                a2 = (float)(exp(-2.0*(double)sig));
            } else if (mode == 7) { // Vicanek paper notation: q = 1/(2*Q*A), s = w0*q = w0/(2*Q*A), a1 = -2*exp(-s)*cos(sqrt(1-q^2)*w0)
                float w0 = 2*PIf*f0/fs;
                float q = 1.0f / (2.0f * Q * A);
                float s = w0 * q;
                a1 = -2.0f * expf(-s) * cosf(sqrtf(1.0f - q*q) * w0);
                a2 = expf(-2.0f * s);
            } else if (mode == 8) { // Same as 7, with Qp = Q*A, q = 0.5f/Qp
                float w0 = 2*PIf*f0*T;
                float q = 0.5f / (Q * A);
                float s = w0 * q;
                a1 = -2.0f * expf(-s) * cosf(w0 * sqrtf(1.0f - q*q));
                a2 = expf(-2.0f * s);
            } else if (mode == 9) { // Using double pow(10, g/20) cast to float!
                float Gd = (float)pow(10.0, (double)g/20.0);
                float Ad = sqrtf(Gd);
                float w0 = 2*PIf*f0/fs;
                float sig = w0/(2*Q*Ad);
                float wd = sqrtf(w0*w0 - sig*sig);
                a1 = -2*expf(-sig)*cosf(wd);
                a2 = expf(-2*sig);
            } else if (mode == 10) { // Complex pole exp(s_p * T): s_p = -sig + j*wd, r = exp(-sig), a1 = -2*Re(p), a2 = |p|^2
                float W0 = 2*PIf*f0;
                float sig = W0/(2*Q*A);
                float wd = sqrtf(W0*W0 - sig*sig);
                float r = expf(-sig*T);
                float pr = r * cosf(wd*T), pi = r * sinf(wd*T);
                a1 = -2.0f * pr;
                a2 = pr*pr + pi*pi;
            } else { // Double s-plane -> float complex pole -> a1, a2
                double Gd = pow(10.0, (double)g/20.0), Ad = sqrt(Gd);
                double w0 = 2*M_PI*(double)f0/48000.0;
                double sig = w0/(2*(double)Q*Ad);
                double wd = sqrt(w0*w0 - sig*sig);
                float pr = (float)(exp(-sig)*cos(wd)), pi = (float)(exp(-sig)*sin(wd));
                a1 = -2.0f * pr;
                a2 = pr*pr + pi*pi;
            }
            int d1 = abs(ulpd(a1, SLOTS[i].a1)), d2 = abs(ulpd(a2, SLOTS[i].a2));
            if (d1 == 0) ex1++; if (d2 == 0) ex2++;
            tot += d1 + d2;
        }
        printf("mode=%2d: ex1=%2d/20 ex2=%2d/20 tot=%3d\n", mode, ex1, ex2, tot);
    }
    return 0;
}
