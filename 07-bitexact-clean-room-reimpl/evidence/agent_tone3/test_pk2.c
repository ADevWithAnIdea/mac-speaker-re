
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int slot;
    float f0, Q, g;
    float b0, b1, b2, a1, a2;
} RefSlot;

static const RefSlot REFS[6] = {
    {  1, 1124.0723876953125f, 1.9751181602478027f, 4.457756042480469f,
       1.019571066f, -1.923816442f, 0.925245583f, -1.922992945f, 0.943993211f },
    {  9, 6000.00390625f, 3.0f, 3.0f,
       1.044233084f, -1.282720208f, 0.764266431f, -1.276517391f, 0.802296638f },
    { 11, 12368.2119140625f, 3.0f, 4.190000057220459f,
       1.121900320f, 0.020396888f, 0.567537487f, 0.055416234f, 0.654418468f },
    { 15, 3978.03466796875f, 3.0f, 3.769963026046753f,
       1.037775517f, -1.625802755f, 0.835425615f, -1.622209311f, 0.869607747f },
    { 19, 202.0f, 1.2000000476837158f, 3.0999999046325684f,
       1.004026175f, -1.981092691f, 0.977759182f, -1.981042624f, 0.981735349f },
    { 29, 360.0f, 1.0f, 2.0f,
       1.005518198f, -1.956840277f, 0.953496277f, -1.956696272f, 0.958870530f },
};

static int ulpd(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    if ((ua >> 31) != (ub >> 31)) return 999999;
    return (ua >> 31) ? (int)(ub - ua) : (int)(ua - ub);
}

int main(void) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;

    // 1. First nail a1, a2 to 0 ULP across ALL 6 slots!
    printf("=== 1. Exact a1, a2 search (printing per-slot ULP) ===\n");
    for (int mode = 0; mode < 10; mode++) {
        int tot = 0;
        int errs[6][2];
        for (int i = 0; i < 6; i++) {
            float f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
            float a1 = 0, a2 = 0;
            if (mode == 0) { // f32: w0 = 2*PIf*(f0/48000.0f), A = sqrtf(powf(10.0f, g/20.0f))
                float w0 = 2.0f * PIf * (f0 / 48000.0f);
                float A = sqrtf(powf(10.0f, g / 20.0f));
                float Qp = Q * A;
                float q = w0 / (2.0f * Qp);
                a1 = -2.0f * expf(-q) * cosf(w0 * sqrtf(1.0f - 1.0f / (4.0f * Qp * Qp)));
                a2 = expf(-2.0f * q);
            } else if (mode == 1) { // f32: w0 = 2*PIf*(f0/48000.0f), A = powf(10.0f, g/40.0f)
                float w0 = 2.0f * PIf * (f0 / 48000.0f);
                float A = powf(10.0f, g / 40.0f);
                float Qp = Q * A;
                float q = w0 / (2.0f * Qp);
                a1 = -2.0f * expf(-q) * cosf(w0 * sqrtf(1.0f - 1.0f / (4.0f * Qp * Qp)));
                a2 = expf(-2.0f * q);
            } else if (mode == 2) { // f32: w0 = (2*PIf/48000.0f)*f0, A = sqrtf(__exp10f(g/20.0f))
                float w0 = (2.0f * PIf / 48000.0f) * f0;
                float A = sqrtf(__exp10f(g / 20.0f));
                float Qp = Q * A;
                float q = w0 / (2.0f * Qp);
                a1 = -2.0f * expf(-q) * cosf(w0 * sqrtf(1.0f - 1.0f / (4.0f * Qp * Qp)));
                a2 = expf(-2.0f * q);
            } else if (mode == 3) { // f32: s_p = -w0/(2*Q*A) + j*sqrt(w0^2 - sigma^2) !! (NO division by 4*Qp^2!)
                float w0 = 2.0f * PIf * (f0 / 48000.0f);
                float A = powf(10.0f, g / 40.0f);
                float sigma = w0 / (2.0f * Q * A);
                float wd = sqrtf(w0 * w0 - sigma * sigma);
                float r = expf(-sigma);
                a1 = -2.0f * r * cosf(wd);
                a2 = r * r;
            } else if (mode == 4) { // Same as 3 but a2 = expf(-2*sigma), A = sqrtf(powf(10, g/20))
                float w0 = 2.0f * PIf * (f0 / 48000.0f);
                float A = sqrtf(powf(10.0f, g / 20.0f));
                float sigma = w0 / (2.0f * Q * A);
                float wd = sqrtf(w0 * w0 - sigma * sigma);
                a1 = -2.0f * expf(-sigma) * cosf(wd);
                a2 = expf(-2.0f * sigma);
            } else if (mode == 5) { // f64 poles -> f32! Wait: why did Slot 11 have +52 ULP vs f64?
                // WAIT A SECOND! CHECK Slot 11 a1 in f64 vs f32!!
                double w0 = 2.0 * PId * (double)f0 / 48000.0;
                double A = pow(10.0, (double)g / 40.0);
                double Qp = (double)Q * A;
                double q = w0 / (2.0 * Qp);
                a1 = (float)(-2.0 * exp(-q) * cos(w0 * sqrt(1.0 - 1.0 / (4.0 * Qp * Qp))));
                a2 = (float)exp(-2.0 * q);
            } else if (mode == 6) { // f64 w0 with f32 PIf?!
                double w0 = 2.0 * (double)PIf * (double)f0 / 48000.0;
                double A = pow(10.0, (double)g / 40.0);
                double Qp = (double)Q * A;
                double q = w0 / (2.0 * Qp);
                a1 = (float)(-2.0 * exp(-q) * cos(w0 * sqrt(1.0 - 1.0 / (4.0 * Qp * Qp))));
                a2 = (float)exp(-2.0 * q);
            } else if (mode == 7) { // f32: fn = f0/48000.0f, w0 = 2*PIf*fn, sigma = w0/(2*Q*A), a2 = expf(-2*sigma), A = expf(g*0.0575646273f)
                float w0 = 2.0f * PIf * (f0 / 48000.0f);
                float A = expf(g * (logf(10.0f) / 40.0f));
                float Qp = Q * A;
                float q = w0 / (2.0f * Qp);
                a1 = -2.0f * expf(-q) * cosf(w0 * sqrtf(1.0f - 1.0f / (4.0f * Qp * Qp)));
                a2 = expf(-2.0f * q);
            } else if (mode == 8) { // f32: w0 = 2*PIf*f0/48000.0f with f32(2*pi) = 6.283185307f? (same as 2*PIf)
                // What about sigma = (PIf * f0 / 48000.0f) / (Q * A) !! (factor of 2 cancelled!)
                float f_norm = f0 / 48000.0f;
                float w0 = 2.0f * PIf * f_norm;
                float A = powf(10.0f, g / 40.0f);
                float Qp = Q * A;
                float q = PIf * f_norm / Qp;
                a1 = -2.0f * expf(-q) * cosf(w0 * sqrtf(1.0f - 1.0f / (4.0f * Qp * Qp)));
                a2 = expf(-2.0f * q);
            } else if (mode == 9) { // Same as 8 with sqrtf(powf(10, g/20))
                float f_norm = f0 / 48000.0f;
                float w0 = 2.0f * PIf * f_norm;
                float A = sqrtf(powf(10.0f, g / 20.0f));
                float Qp = Q * A;
                float q = PIf * f_norm / Qp;
                a1 = -2.0f * expf(-q) * cosf(w0 * sqrtf(1.0f - 1.0f / (4.0f * Qp * Qp)));
                a2 = expf(-2.0f * q);
            }
            errs[i][0] = ulpd(a1, REFS[i].a1);
            errs[i][1] = ulpd(a2, REFS[i].a2);
            tot += abs(errs[i][0]) + abs(errs[i][1]);
        }
        printf("mode %d (tot=%2d):", mode, tot);
        for (int i = 0; i < 6; i++) printf(" s%d=(%+d,%+d)", REFS[i].slot, errs[i][0], errs[i][1]);
        printf("\n");
    }

    // 2. Inspect Slot 19 & Slot 1 exact b0, b1, b2 vs f64-all-the-way!
    printf("\n=== 2. Per-slot ULP error of f64-all-the-way (with f32 a1,a2 vs f64 a1,a2) ===\n");
    for (int use_f32_a = 0; use_f32_a < 2; use_f32_a++) {
        printf("  use_f32_a=%d:\n", use_f32_a);
        for (int i = 0; i < 6; i++) {
            double f0 = REFS[i].f0, Q = REFS[i].Q, g = REFS[i].g;
            double G = pow(10.0, g / 20.0), A = sqrt(G);
            double w0 = 2.0 * PId * f0 / 48000.0;
            double Qp = Q * A, q = w0 / (2.0 * Qp);
            double a1 = use_f32_a ? (double)REFS[i].a1 : (-2.0 * exp(-q) * cos(w0 * sqrt(1.0 - 1.0/(4.0*Qp*Qp))));
            double a2 = use_f32_a ? (double)REFS[i].a2 : exp(-2.0 * q);
            double A0 = (1+a1+a2)*(1+a1+a2);
            double u1 = 8000.0/f0, t1 = 1-u1*u1;
            double u2 = 16000.0/f0, t2 = 1-u2*u2;
            double H1 = (t1*t1 + (u1*A/Q)*(u1*A/Q)) / (t1*t1 + (u1/(Q*A))*(u1/(Q*A)));
            double H2 = (t2*t2 + (u2*A/Q)*(u2*A/Q)) / (t2*t2 + (u2/(Q*A))*(u2/(Q*A)));
            double M0 = A0;
            double M1 = (1 + a1*a1 + a2*a2 + a1 - a2 + a1*a2) * H1;
            double M2 = (1 + a1*a1 + a2*a2 - a1 - a2 - a1*a2) * H2;
            double B0 = M0, B1 = B0 + 2*(M2 - M1), B2 = (6*M1 - 4*B0 - 2*M2)/3.0;
            double W = 0.5*(sqrt(B0) + sqrt(B1));
            float b1 = (float)(0.5*(sqrt(B0) - sqrt(B1)));
            float b0 = (float)(0.5*(W + sqrt(W*W + B2)));
            float b2 = (float)(W - b0);
            printf("    Slot %2d: db0=%+3d db1=%+3d db2=%+3d (ref b0=%.9f pred=%.9f)\n",
                   REFS[i].slot, ulpd(b0, REFS[i].b0), ulpd(b1, REFS[i].b1), ulpd(b2, REFS[i].b2), REFS[i].b0, b0);
        }
    }
    return 0;
}
