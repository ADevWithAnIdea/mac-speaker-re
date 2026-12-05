
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// The 4 extreme 20Hz cases + 2 real AID37 slots (19, 29):
// Target disc = (b0 - b2)^2 (or < 0 for fallback at case 1!)
typedef struct {
    const char *name;
    float f0, Q, g;
    float a1, a2;
    float b0, b1, b2; // if fallback, b0==1.0
    int fallback;
} Case;

static const Case CASES[6] = {
    { "20/2/6",   20.0f,  2.0f, 6.0f, -1.999066830f, 0.999073744f, 1.000391841f, -1.999067426f, 0.998682499f, 0 },
    { "20/5/1",   20.0f,  5.0f, 1.0f, -1.999499917f, 0.999505341f, 1.000000000f, -1.999499917f, 0.999505341f, 1 },
    { "20/10/.5", 20.0f, 10.0f, 0.5f, -1.999738812f, 0.999745667f, 1.000240684f, -1.999738693f, 0.999504864f, 0 },
    { "20/10/6",  20.0f, 10.0f, 6.0f, -1.999807835f, 0.999814689f, 1.000264764f, -1.999807715f, 0.999549806f, 0 },
    { "s19",     202.0f, 1.2000000476837158f, 3.0999999046325684f, -1.981042624f, 0.981735349f, 1.004026175f, -1.981092691f, 0.977759182f, 0 },
    { "s29",     360.0f, 1.0f, 2.0f, -1.956696272f, 0.958870530f, 1.005518198f, -1.956840277f, 0.953496277f, 0 },
};

int main(void) {
    const float PIf = 3.14159265358979323846f;
    const float fs = 48000.0f;

    // Wait: FIRST check our exact target discs!
    printf("Targets:\n");
    for (int i = 0; i < 6; i++) {
        float d = (CASES[i].b0 - CASES[i].b2);
        printf("  %-8s: fallback=%d, (b0-b2)^2=%.6e, b0=%.9f, b1=%.9f, b2=%.9f\n",
               CASES[i].name, CASES[i].fallback, d*d, CASES[i].b0, CASES[i].b1, CASES[i].b2);
    }

    // Notice on 20/10/0.5: (b0-b2)^2 = 5.4143e-7!
    // What is W = b0 + b2 = 1.99974555, W^2 = 3.9989822!
    // Look at 1 ULP of 4.0: 2.3841858e-7!
    // Notice 5.4143e-7 - 7.2786e-8 = +4.686e-7 = +1.965 ULP!
    // Now test a wide sweep of (A_mode, H_mode, B_mode, disc_mode) and filter by:
    //   1) case 1 (20/5/1) has disc < 0!
    //   2) case 2 (20/10/0.5) has disc within 5e-8 of 5.4143e-7!
    //   3) case 3 (20/10/6) has disc within 5e-8 of 5.1116e-7!
    //   4) case 0 (20/2/6) has disc within 1e-7 of 2.9219e-6!
    printf("\nSearching exact matches across 20Hz cases...\n");
    for (int am = 0; am < 8; am++) {
        for (int hm = 0; hm < 6; hm++) {
            for (int bm = 0; bm < 14; bm++) {
                int ok = 1;
                float discs[6], b0s[6], b1s[6], b2s[6];
                for (int i = 0; i < 6; i++) {
                    float f0 = CASES[i].f0, Q = CASES[i].Q, g = CASES[i].g;
                    float a1 = CASES[i].a1, a2 = CASES[i].a2;
                    float G = powf(10.0f, g / 20.0f), A = sqrtf(G);
                    float s0 = 1.0f + a1 + a2;
                    float M0 = s0 * s0;
                    float A_1 = 0, A_2 = 0;
                    if (am == 0) {
                        A_1 = 1.0f + a1*a1 + a2*a2 + a1 - a2 + a1*a2;
                        A_2 = 1.0f + a1*a1 + a2*a2 - a1 - a2 - a1*a2;
                    } else if (am == 1) {
                        float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = 0.8660254037844386f*(a1+a2);
                        float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = 0.8660254037844386f*(a1-a2);
                        A_1 = r1*r1 + i1*i1; A_2 = r2*r2 + i2*i2;
                    } else if (am == 2) {
                        float c1 = cosf(PIf/3.0f), s1 = sinf(PIf/3.0f);
                        float c2 = cosf(2.0f*PIf/3.0f), s2 = sinf(2.0f*PIf/3.0f);
                        float r1 = 1.0f + a1*c1 + a2*c2, i1 = -a1*s1 - a2*s2;
                        float r2 = 1.0f + a1*c2 + a2*c1, i2 = -a1*s2 + a2*s1;
                        A_1 = r1*r1 + i1*i1; A_2 = r2*r2 + i2*i2;
                    } else if (am == 3) {
                        float A1 = (1.0f - a1 + a2)*(1.0f - a1 + a2), A2 = -4.0f * a2;
                        A_1 = 0.75f*M0 + 0.25f*A1 + 0.75f*A2;
                        A_2 = 0.25f*M0 + 0.75f*A1 + 0.75f*A2;
                    } else if (am == 4) {
                        float base = 1.0f + a1*a1 + a2*a2 - a2;
                        float diff = a1 * (1.0f + a2);
                        A_1 = base + diff; A_2 = base - diff;
                    } else if (am == 5) {
                        float c0 = 1.0f + a1*a1 + a2*a2;
                        float c1 = a1 * (1.0f + a2);
                        A_1 = c0 + c1 - a2; A_2 = c0 - c1 - a2;
                    } else if (am == 6) {
                        // A(z) evaluated at z = exp(j*w) using cosf(w) and sinf(w):
                        float w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                        float r1 = 1.0f + a1*cosf(w1) + a2*cosf(2.0f*w1), i1 = a1*sinf(w1) + a2*sinf(2.0f*w1);
                        float r2 = 1.0f + a1*cosf(w2) + a2*cosf(2.0f*w2), i2 = a1*sinf(w2) + a2*sinf(2.0f*w2);
                        A_1 = r1*r1 + i1*i1; A_2 = r2*r2 + i2*i2;
                    } else {
                        // 1 + a2^2 + a1^2 + a1*(1+a2) - a2
                        float c0 = 1.0f + a2*a2 + a1*a1;
                        float c1 = a1*(1.0f + a2);
                        A_1 = (c0 - a2) + c1; A_2 = (c0 - a2) - c1;
                    }

                    float H1 = 0, H2 = 0;
                    if (hm == 0) {
                        float u1 = (fs/6.0f)/f0, t1 = 1.0f - u1*u1, q1 = (u1/Q)*(u1/Q);
                        float u2 = (fs/3.0f)/f0, t2 = 1.0f - u2*u2, q2 = (u2/Q)*(u2/Q);
                        H1 = (t1*t1 + G*q1) / (t1*t1 + q1/G);
                        H2 = (t2*t2 + G*q2) / (t2*t2 + q2/G);
                    } else if (hm == 1) {
                        float w0 = 2.0f*PIf*(f0/fs), w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                        float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                        float q1 = w0*w1/Q, q2 = w0*w2/Q;
                        H1 = (d1*d1 + G*q1*q1) / (d1*d1 + q1*q1/G);
                        H2 = (d2*d2 + G*q2*q2) / (d2*d2 + q2*q2/G);
                    } else if (hm == 2) {
                        float w0 = 2.0f*PIf*f0/fs, w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                        float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                        float q1 = w0*w1/Q, q2 = w0*w2/Q;
                        H1 = (d1*d1 + G*q1*q1) / (d1*d1 + q1*q1/G);
                        H2 = (d2*d2 + G*q2*q2) / (d2*d2 + q2*q2/G);
                    } else if (hm == 3) {
                        float f1 = fs/6.0f, f2 = fs/3.0f;
                        float d1 = f0*f0 - f1*f1, d2 = f0*f0 - f2*f2;
                        float n1 = f0*f1*A/Q, m1 = f0*f1/(Q*A);
                        float n2 = f0*f2*A/Q, m2 = f0*f2/(Q*A);
                        H1 = (d1*d1 + n1*n1) / (d1*d1 + m1*m1);
                        H2 = (d2*d2 + n2*n2) / (d2*d2 + m2*m2);
                    } else if (hm == 4) {
                        float u1 = f0/(fs/6.0f), t1 = 1.0f - u1*u1, q1 = (u1/Q)*(u1/Q);
                        float u2 = f0/(fs/3.0f), t2 = 1.0f - u2*u2, q2 = (u2/Q)*(u2/Q);
                        H1 = (t1*t1 + G*q1) / (t1*t1 + q1/G);
                        H2 = (t2*t2 + G*q2) / (t2*t2 + q2/G);
                    } else {
                        // Analog H(j*u) with G from expf? Or A = powf(10, g/40)!
                        float A2 = powf(10.0f, g/40.0f);
                        float w0 = 2.0f*PIf*(f0/fs), w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                        float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                        float n1 = w0*w1*A2/Q, m1 = w0*w1/(Q*A2);
                        float n2 = w0*w2*A2/Q, m2 = w0*w2/(Q*A2);
                        H1 = (d1*d1 + n1*n1) / (d1*d1 + m1*m1);
                        H2 = (d2*d2 + n2*n2) / (d2*d2 + m2*m2);
                    }

                    float M1 = A_1 * H1, M2 = A_2 * H2;
                    float B0 = M0, B1, B2;
                    if (bm < 7) B1 = B0 + 2.0f*(M2 - M1);
                    else B1 = B0 - 2.0f*M1 + 2.0f*M2;
                    int bm7 = bm % 7;
                    if (bm7 == 0) B2 = (6.0f*M1 - 4.0f*B0 - 2.0f*M2) / 3.0f;
                    else if (bm7 == 1) B2 = (4.0f*M1 - 3.0f*B0 - B1) / 3.0f;
                    else if (bm7 == 2) B2 = 2.0f*M1 - (4.0f/3.0f)*B0 - (2.0f/3.0f)*M2;
                    else if (bm7 == 3) B2 = (4.0f/3.0f)*M1 - B0 - (1.0f/3.0f)*B1;
                    else if (bm7 == 4) B2 = 2.0f*(3.0f*M1 - 2.0f*B0 - M2) / 3.0f;
                    else if (bm7 == 5) B2 = (-4.0f*B0 + 6.0f*M1 - 2.0f*M2) / 3.0f;
                    else B2 = (4.0f*M1 - 3.0f*B0 - B1) * (1.0f/3.0f);

                    float sB1 = sqrtf(B1);
                    float W = 0.5f*(s0 + sB1);
                    float disc = W*W + B2;
                    discs[i] = disc;
                    if (i == 1 && disc >= 0.0f) { ok = 0; break; }
                    if (i != 1 && disc < 0.0f) { ok = 0; break; }
                    if (i == 2 && fabsf(disc - 5.4143e-7f) > 1.5e-7f) { ok = 0; break; }
                    if (i == 3 && fabsf(disc - 5.1116e-7f) > 1.5e-7f) { ok = 0; break; }
                    if (i == 0 && fabsf(disc - 2.9219e-6f) > 3.0e-7f) { ok = 0; break; }
                    if (i >= 4) {
                        float b0 = 0.5f*(W + sqrtf(disc));
                        float b1 = 0.5f*(s0 - sB1);
                        float b2 = W - b0;
                        b0s[i]=b0; b1s[i]=b1; b2s[i]=b2;
                    }
                }
                if (ok) {
                    printf("HIT am=%d hm=%d bm=%2d: d0=%.3e d1=%.3e d2=%.3e d3=%.3e | s19 db0=%+.2e s29 db0=%+.2e\n",
                           am, hm, bm, discs[0], discs[1], discs[2], discs[3],
                           b0s[4]-CASES[4].b0, b0s[5]-CASES[5].b0);
                }
            }
        }
    }
    return 0;
}
