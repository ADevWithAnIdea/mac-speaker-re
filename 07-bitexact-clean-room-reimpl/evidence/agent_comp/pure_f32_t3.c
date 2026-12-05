
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#pragma STDC FP_CONTRACT OFF

static float eval_mag(float b0, float b1, float b2, float a1, float a2, double f) {
    double w = 2.0 * M_PI * f / 48000.0;
    double c1 = cos(w), s1 = -sin(w), c2 = cos(2*w), s2 = -sin(2*w);
    double nr = b0 + b1*c1 + b2*c2, ni = b1*s1 + b2*s2;
    double dr = 1.0 + a1*c1 + a2*c2, di = a1*s1 + a2*s2;
    return (float)sqrt((nr*nr + ni*ni) / (dr*dr + di*di));
}

void test_pure_f32(void) {
    const float PIf = 3.14159265358979323846f;
    const float s32 = 0.8660254037844386f;
    float f0s[2] = {200.00006103515625f, 200.0f};
    for (int alg = 0; alg <= 1; alg++) {
        for (int ord = 0; ord < 3; ord++) {
            float mags[2];
            for (int k = 0; k < 2; k++) {
                float ff0 = f0s[k] * 0.8037581f;
                float fg = 3.4106935f;
                float fQ = (alg == 0) ? 0.8000557f : 0.9731920f;
                float G = powf(10.0f, fg * 0.05f);
                float A = sqrtf(G);
                float Qp = (alg == 0) ? (fQ * G) : (fQ * A);
                float w0 = (2.0f * PIf * ff0) / 48000.0f;
                float sig = (w0 / (2.0f * fQ)) / ((alg == 0) ? G : A);
                float a1 = -2.0f * expf(-sig) * cosf(sqrtf(w0*w0 - sig*sig));
                float a2 = expf(-2.0f * sig);
                float r1 = 1.0f + 0.5f * a1 - 0.5f * a2, i1 = s32 * (a1 + a2), A1 = r1*r1 + i1*i1;
                float r2 = 1.0f - 0.5f * a1 - 0.5f * a2, i2 = s32 * (a1 - a2), A2 = r2*r2 + i2*i2;
                float w1 = PIf / 3.0f, w2 = 2.0f * PIf / 3.0f;
                float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                float n1 = (alg==0)?(w0*w1/fQ):(w0*w1*A/fQ), k1 = (alg==0)?(w0*w1/Qp):(w0*w1/(fQ*A));
                float n2 = (alg==0)?(w0*w2/fQ):(w0*w2*A/fQ), k2 = (alg==0)?(w0*w2/Qp):(w0*w2/(fQ*A));
                float h1sq = (d1*d1 + n1*n1) / (d1*d1 + k1*k1);
                float h2sq = (d2*d2 + n2*n2) / (d2*d2 + k2*k2);
                float s0 = 1.0f + a1 + a2;
                float M0 = s0 * s0;
                float M1 = A1 * h1sq;
                float M2 = A2 * h2sq;
                float B1, B2;
                if (ord == 0) {
                    B1 = M0 - 2.0f*M1 + 2.0f*M2;
                    B2 = 2.0f*M1 - (4.0f/3.0f)*M0 - (2.0f/3.0f)*M2;
                } else if (ord == 1) {
                    B1 = (M0 + 2.0f*M2) - 2.0f*M1;
                    B2 = 2.0f*M1 - ((4.0f/3.0f)*M0 + (2.0f/3.0f)*M2);
                } else {
                    float h1 = sqrtf(h1sq), h2 = sqrtf(h2sq);
                    M1 = A1 * (h1*h1); M2 = A2 * (h2*h2);
                    B1 = M0 - 2.0f*M1 + 2.0f*M2;
                    B2 = 2.0f*M1 - (4.0f/3.0f)*M0 - (2.0f/3.0f)*M2;
                }
                float sB1 = sqrtf(B1);
                float W = 0.5f * (s0 + sB1);
                float b1 = 0.5f * (s0 - sB1);
                float b0 = 0.5f * (W + sqrtf(W*W + B2));
                float b2 = W - b0;
                mags[k] = eval_mag(b0, b1, b2, a1, a2, 160.8);
            }
            printf("alg=%d ord=%d: f0=200.000061 -> %.6f | f0=200.0 -> %.6f | diff=%+.6f\n",
                   alg, ord, mags[0], mags[1], mags[0] - mags[1]);
        }
    }
}
