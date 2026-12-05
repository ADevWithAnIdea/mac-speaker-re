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

typedef struct { float f0; int hp; float b0, b1, b2, a1, a2; } Case;
static const Case CASES[] = {
    {   500.0f, 0, 0.001023203f,  0.002046406f, 0.001023203f, -1.907501578f, 0.911594450f },
    {  1000.0f, 0, 0.003916115f,  0.007832229f, 0.003916113f, -1.815341115f, 0.831005573f },
    {  2495.068603515625f, 0, 0.021543860f, 0.043087717f, 0.021543851f, -1.544002771f, 0.630178154f },
    {  6000.0f, 0, 0.097631082f,  0.195262149f, 0.097631067f, -0.942809045f, 0.333333343f },
    {  7000.0f, 0, 0.125317812f,  0.250635624f, 0.125317797f, -0.779970646f, 0.281241894f },
    {  8000.0f, 0, 0.155051038f,  0.310102075f, 0.155051023f, -0.620204031f, 0.240408197f },
    { 10000.0f, 0, 0.220194697f,  0.440389365f, 0.220194697f, -0.307566404f, 0.188345164f },
    { 16000.0f, 0, 0.465153098f,  0.930306196f, 0.465153098f,  0.620204151f, 0.240408212f },
    { 18000.0f, 0, 0.569035590f,  1.138071179f, 0.569035590f,  0.942809045f, 0.333333343f },
    { 20000.0f, 0, 0.689306140f,  1.378612280f, 0.689306140f,  1.279632330f, 0.477592230f },
    {   500.0f, 1, 0.954774022f, -1.909548044f, 0.954774022f, -1.907501578f, 0.911594450f },
    {  1000.0f, 1, 0.911586642f, -1.823173285f, 0.911586642f, -1.815341115f, 0.831005573f },
    {  2500.0f, 1, 0.793181300f, -1.586362600f, 0.793181300f, -1.543121099f, 0.629603982f },
    {  6000.0f, 1, 0.569035590f, -1.138071179f, 0.569035590f, -0.942809045f, 0.333333343f },
    { 16000.0f, 1, 0.155051023f, -0.310102046f, 0.155051008f,  0.620204151f, 0.240408212f },
    { 18000.0f, 1, 0.097631074f, -0.195262164f, 0.097631060f,  0.942809045f, 0.333333343f },
    { 20000.0f, 1, 0.049489975f, -0.098979950f, 0.049489971f,  1.279632330f, 0.477592230f },
};

int main(void) {
    const float PIf = 3.14159265358979323846f, fs = 48000.0f;
    // Prototype Butter2 at fs/4 (K=1):
    // H_p(z) = (1 + 2 z^-1 + z^-2) / ( (2+sqrt2) + 0*z^-1 + (2-sqrt2)*z^-2 )
    // Normalized: b0p = 1/(2+sqrt2), b1p = 2*b0p, b2p = b0p, a0p = 1, a1p = 0, a2p = (2-sqrt2)/(2+sqrt2)
    // Wait: OR unnormalized b = [1, 2, 1], a = [2+sqrt2, 0, 2-sqrt2]!
    // Let's test BOTH normalized & unnormalized prototype, AND all alpha formulas!
    float s2 = sqrtf(2.0f);
    for (int proto = 0; proto < 3; proto++) {
        // proto 0: normalized LP prototype at fs/4
        // proto 1: unnormalized LP prototype at fs/4 (a0=2+s2, a1=0, a2=2-s2, b=[1,2,1])
        // proto 2: bilinear from s-plane prototype (s^2 + sqrt2*s + 1) with K = tan(pi*f0/fs) in various ways? No, Constantinides!
        float b0p, b1p, b2p, a0p, a1p, a2p;
        if (proto == 0) {
            float d = 2.0f + s2;
            b0p = 1.0f/d; b1p = 2.0f/d; b2p = 1.0f/d;
            a0p = 1.0f; a1p = 0.0f; a2p = (2.0f - s2)/d;
        } else if (proto == 1) {
            b0p = 1.0f; b1p = 2.0f; b2p = 1.0f;
            a0p = 2.0f + s2; a1p = 0.0f; a2p = 2.0f - s2;
        } else {
            // proto 2: 2nd-order digital Butter at fs/4 via exact f64 cast to f32
            double s2d = sqrt(2.0), dd = 2.0 + s2d;
            b0p = (float)(1.0/dd); b1p = (float)(2.0/dd); b2p = (float)(1.0/dd);
            a0p = 1.0f; a1p = 0.0f; a2p = (float)((2.0 - s2d)/dd);
        }
        for (int am = 0; am < 6; am++) {
            for (int om = 0; om < 3; om++) {
                int tot = 0, maxu = 0, ex = 0;
                for (int i = 0; i < 17; i++) {
                    float f0 = CASES[i].f0;
                    int hp = CASES[i].hp;
                    float w0 = 2.0f*PIf*(f0/fs);
                    float a;
                    if (am == 0) { float K = tanf(PIf*f0/fs); a = (1.0f - K)/(1.0f + K); }
                    else if (am == 1) { float K = tanf(0.5f*w0); a = (1.0f - K)/(1.0f + K); }
                    else if (am == 2) { a = -sinf(0.5f*(w0 - PIf/2.0f)) / sinf(0.5f*(w0 + PIf/2.0f)); }
                    else if (am == 3) { a = cosf(0.5f*(w0 + PIf/2.0f)) / cosf(0.5f*(w0 - PIf/2.0f)); }
                    else if (am == 4) { a = (1.0f - sinf(w0)) / cosf(w0); }
                    else { float K = (float)tan(M_PI*(double)f0/48000.0); a = (1.0f - K)/(1.0f + K); }
                    // For HPF: LP-to-HP is z^-1 -> -(z^-1 + a_hp)/(1 + a_hp*z^-1) where a_hp = -a!
                    // Equivalently: replace z^-1 -> (-z^-1 + a)/(1 - a*z^-1) = -((z^-1 - a)/(1 - a*z^-1))?
                    // Check: for HPF with cutoff w0, LP-to-HP maps pi/2 -> w0:
                    //   z_p^-1 = -(z^-1 + alpha_h) / (1 + alpha_h * z^-1) where alpha_h = -cos((w0 + pi/2)/2) / cos((w0 - pi/2)/2) = -a!
                    //   Wait: at z = exp(j*w0), z_p^-1 = -(e^{-jw0} - a)/(1 - a*e^{-jw0}) = -j => LP(pi/2) -> HP(w0)!
                    //   Notice that is IDENTICAL to flipping signs of b1p and a1p, then applying LP-to-LP with a!
                    float bp1 = hp ? -b1p : b1p;
                    float ap1 = hp ? -a1p : a1p;
                    float a2 = a * a;
                    float b0n, b1n, b2n, a0n, a1n, a2n;
                    if (om == 0) {
                        b0n = b0p - a*bp1 + a2*b2p;
                        b1n = -2.0f*a*b0p + (1.0f + a2)*bp1 - 2.0f*a*b2p;
                        b2n = a2*b0p - a*bp1 + b2p;
                        a0n = a0p - a*ap1 + a2*a2p;
                        a1n = -2.0f*a*a0p + (1.0f + a2)*ap1 - 2.0f*a*a2p;
                        a2n = a2*a0p - a*ap1 + a2p;
                    } else if (om == 1) {
                        b0n = b0p + a*(-bp1 + a*b2p);
                        b1n = bp1*(1.0f + a2) - 2.0f*a*(b0p + b2p);
                        b2n = b2p + a*(-bp1 + a*b0p);
                        a0n = a0p + a*(-ap1 + a*a2p);
                        a1n = ap1*(1.0f + a2) - 2.0f*a*(a0p + a2p);
                        a2n = a2p + a*(-ap1 + a*a0p);
                    } else {
                        // Direct HP substitution: z^-1 -> -(z^-1 - a)/(1 - a*z^-1) with a_use = -a?
                        // Actually same as om=0 with different parenthesization:
                        b0n = (b0p + a2*b2p) - a*bp1;
                        b1n = (1.0f + a2)*bp1 - 2.0f*a*(b0p + b2p);
                        b2n = (a2*b0p + b2p) - a*bp1;
                        a0n = (a0p + a2*a2p) - a*ap1;
                        a1n = (1.0f + a2)*ap1 - 2.0f*a*(a0p + a2p);
                        a2n = (a2*a0p + a2p) - a*ap1;
                    }
                    float b0 = b0n/a0n, b1 = b1n/a0n, b2 = b2n/a0n, A1 = a1n/a0n, A2 = a2n/a0n;
                    int d0=abs(ulpd(b0,CASES[i].b0)), d1=abs(ulpd(b1,CASES[i].b1)), d2=abs(ulpd(b2,CASES[i].b2));
                    int d3=abs(ulpd(A1,CASES[i].a1)), d4=abs(ulpd(A2,CASES[i].a2));
                    int m = d0; if(d1>m)m=d1; if(d2>m)m=d2; if(d3>m)m=d3; if(d4>m)m=d4;
                    if (m == 0) ex++;
                    if (m > maxu) maxu = m;
                    tot += d0+d1+d2+d3+d4;
                }
                if (am==0 || tot < 250) {
                    printf("proto=%d am=%d om=%d: ex=%2d/17 max=%3d tot=%4d\n", proto, am, om, ex, maxu, tot);
                }
            }
        }
    }
    return 0;
}
