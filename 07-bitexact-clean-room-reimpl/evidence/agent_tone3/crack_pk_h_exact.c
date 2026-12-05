#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "pk20_data.h"

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

static float eval_h(int hm, float w, float w0, float Q, float G, float A, float invA) {
    if (hm == 0) {
        float d = w0*w0 - w*w;
        float n = w0*w*A/Q, k = w0*w/(Q*A);
        return sqrtf((d*d + n*n) / (d*d + k*k));
    } else if (hm == 1) {
        float d = w0*w0 - w*w;
        float b = w0*w/Q; float b2 = b*b; float d2 = d*d;
        return sqrtf((d2 + G*b2) / (d2 + b2/G));
    } else if (hm == 2) {
        float d = w0*w0 - w*w;
        float b = w0*w/Q; float b2 = b*b; float d2 = d*d;
        float invG = 1.0f / G;
        return sqrtf((d2 + G*b2) / (d2 + invG*b2));
    } else if (hm == 3) {
        float d = w*w - w0*w0;
        float b = w*w0/Q; float b2 = b*b; float d2 = d*d;
        return sqrtf((d2 + G*b2) / (d2 + b2/G));
    } else if (hm == 4) {
        float d = w0*w0 - w*w;
        float n = (w0*w/Q)*A, k = (w0*w/Q)/A;
        return sqrtf((d*d + n*n) / (d*d + k*k));
    } else if (hm == 5) {
        float d = w0*w0 - w*w;
        float n = (w0*w/Q)*A, k = (w0*w/Q)*invA;
        return sqrtf((d*d + n*n) / (d*d + k*k));
    } else if (hm == 6) {
        /* 1 + (G^2-1) / (1 + G*Q^2*(w/w0 - w0/w)^2) -> sqrtf! */
        float x = w/w0 - w0/w;
        return sqrtf(1.0f + (G*G - 1.0f) / (1.0f + G*Q*Q*x*x));
    } else if (hm == 7) {
        /* sqrtf((1 + G*x2) / (1 + x2/G)) where x = (w*w0/Q) / (w0^2 - w^2) */
        float x = (w*w0 / Q) / (w0*w0 - w*w);
        float x2 = x*x;
        return sqrtf((1.0f + G*x2) / (1.0f + x2/G));
    } else if (hm == 8) {
        /* x = 1 / (Q * (w/w0 - w0/w)) */
        float r = w/w0 - w0/w;
        float r2 = Q*Q*r*r;
        return sqrtf((r2 + G) / (r2 + 1.0f/G));
    } else if (hm == 9) {
        /* sqrtf((Q^2*(w/w0 - w0/w)^2 + G) / (Q^2*(w/w0 - w0/w)^2 + 1/G)) via u = w/w0 */
        float u = w / w0;
        float r = Q * (u - 1.0f/u);
        float r2 = r*r;
        return sqrtf((r2 + G) / (r2 + 1.0f/G));
    } else if (hm == 10) {
        /* same with (1 - u^2)^2 + (u*A/Q)^2 */
        float u = w / w0;
        float d = 1.0f - u*u;
        float n = u * A / Q, k = u / (Q * A);
        return sqrtf((d*d + n*n) / (d*d + k*k));
    } else if (hm == 11) {
        /* same with u = w0 / w */
        float u = w0 / w;
        float d = 1.0f - u*u;
        float n = u * A / Q, k = u / (Q * A);
        return sqrtf((d*d + n*n) / (d*d + k*k));
    } else if (hm == 12) {
        /* u = w/w0, d = u^2 - 1, b = u/Q, (d^2 + G*b^2)/(d^2 + b^2/G) */
        float u = w / w0;
        float d = u*u - 1.0f;
        float b = u / Q;
        return sqrtf((d*d + G*b*b) / (d*d + b*b/G));
    } else if (hm == 13) {
        /* Vicanek peaking analog |H(w)|^2 = ((1 - u^2)^2 + (G*u/Qp)^2) / ((1 - u^2)^2 + (u/Qp)^2)
           where Qp = Q*A! Notice G/Qp = A/Q! */
        float u = w / w0;
        float d = 1.0f - u*u;
        float Qp = Q * A;
        float b = u / Qp;
        float b2 = b*b, d2 = d*d;
        return sqrtf((d2 + G*G*b2) / (d2 + b2));
    } else if (hm == 14) {
        /* Vicanek with w0, w: d = w0^2 - w^2, Qp = Q*A, b = w0*w/Qp, (d^2 + G^2*b^2)/(d^2 + b^2) */
        float d = w0*w0 - w*w;
        float Qp = Q * A;
        float b = w0*w / Qp;
        return sqrtf((d*d + G*G*b*b) / (d*d + b*b));
    } else if (hm == 15) {
        /* Same as 14 with sqrtf(num) / sqrtf(den) */
        float d = w0*w0 - w*w;
        float Qp = Q * A;
        float b = w0*w / Qp;
        return sqrtf(d*d + G*G*b*b) / sqrtf(d*d + b*b);
    } else if (hm == 16) {
        /* Same as 13 with NO sqrtf -> return sqrtf? no, test sqrtf(1 + (G^2-1)*b^2/(d^2+b^2))! */
        float u = w / w0;
        float d = 1.0f - u*u;
        float Qp = Q * A;
        float b = u / Qp;
        float b2 = b*b, d2 = d*d;
        return sqrtf(1.0f + (G*G - 1.0f) * b2 / (d2 + b2));
    } else if (hm == 17) {
        /* Same as 16 with w0^2 - w^2! */
        float d = w0*w0 - w*w;
        float Qp = Q * A;
        float b = w0*w / Qp;
        float b2 = b*b, d2 = d*d;
        return sqrtf(1.0f + (G*G - 1.0f) * b2 / (d2 + b2));
    } else if (hm == 18) {
        /* Complex ratio |num|/|den| via hypotf */
        float d = w0*w0 - w*w;
        float Qp = Q * A;
        float b = w0*w / Qp;
        return hypotf(d, G*b) / hypotf(d, b);
    } else if (hm == 19) {
        /* 1 + (G - 1)*... NO, |H| with Qz = Q/A, Qp = Q*A: d = (w/w0 - w0/w) */
        float d = w/w0 - w0/w;
        float Qp = Q * A;
        return sqrtf((d*d + G*G/(Qp*Qp)) / (d*d + 1.0f/(Qp*Qp)));
    } else if (hm == 20) {
        /* 1 + (G^2-1) / (1 + Qp^2*(w/w0 - w0/w)^2) -> sqrtf! */
        float d = w/w0 - w0/w;
        float Qp = Q * A;
        float x = Qp * d;
        return sqrtf(1.0f + (G*G - 1.0f) / (1.0f + x*x));
    } else if (hm == 21) {
        /* ((w0^2 - w^2)^2 + (G * w0 * w / Qp)^2) / ((w0^2 - w^2)^2 + (w0 * w / Qp)^2) with 1/Qp */
        float d = w0*w0 - w*w;
        float bw = w0 / (Q * A);
        float im_p = w * bw, im_z = G * im_p;
        return sqrtf((d*d + im_z*im_z) / (d*d + im_p*im_p));
    } else if (hm == 22) {
        /* Same as 21 with bw = 2*sig = w0 / Qp! */
        float d = w0*w0 - w*w;
        float sig = w0 / (2.0f * Q * A);
        float im_p = 2.0f * sig * w;
        float im_z = G * im_p;
        return sqrtf((d*d + im_z*im_z) / (d*d + im_p*im_p));
    } else {
        /* f32 d = w0^2 - w^2, bw_z = 2*sig*G = w0*A/Q, bw_p = 2*sig = w0/(Q*A) */
        float d = w0*w0 - w*w;
        float sig = w0 / (2.0f * Q * A);
        float im_p = 2.0f * sig * w;
        float im_z = 2.0f * sig * G * w;
        return sqrtf((d*d + im_z*im_z) / (d*d + im_p*im_p));
    }
}

typedef struct { int hm, wm, gm, am, tot, maxu, ex0, ex1, ex2; } Res;
static int cmp_res(const void *a, const void *b) { return ((const Res*)a)->tot - ((const Res*)b)->tot; }

int main(int argc, char **argv) {
    const char *tag = argc > 1 ? argv[1] : "";
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float s32 = 0.8660254037844386f;

    Res R[4096]; int nr = 0;
    for (int hm = 0; hm < 24; hm++)
    for (int wm = 0; wm < 4; wm++)
    for (int gm = 0; gm < 2; gm++)
    for (int am = 0; am < 3; am++) {
        int ex0=0, ex1=0, ex2=0, tot=0, maxu=0;
        for (int i = 0; i < N_PK; i++) {
            float f0 = PK20[i].f0, Q = PK20[i].Q, g = PK20[i].g;
            float a1 = PK20[i].a1, a2 = PK20[i].a2;

            float G = (gm == 0) ? powf(10.0f, 0.05f * g) : powf(10.0f, g / 20.0f);
            float A = sqrtf(G), invA = 1.0f / A;

            float w0, w1, w2;
            if (wm == 0) {
                w0 = (float)(2.0 * PId * (double)f0 / 48000.0);
                w1 = PIf / 3.0f; w2 = 2.0f * PIf / 3.0f;
            } else if (wm == 1) {
                w0 = 2.0f * PIf * f0 / 48000.0f;
                w1 = PIf / 3.0f; w2 = 2.0f * PIf / 3.0f;
            } else if (wm == 2) {
                w0 = f0; w1 = 8000.0f; w2 = 16000.0f;
            } else {
                w0 = f0 / 48000.0f; w1 = 1.0f / 6.0f; w2 = 1.0f / 3.0f;
            }

            float h1 = eval_h(hm, w1, w0, Q, G, A, invA);
            float h2 = eval_h(hm, w2, w0, Q, G, A, invA);

            double A1, A2;
            if (am == 0) {
                float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32*(a1 + a2);
                float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32*(a1 - a2);
                A1 = (double)(r1*r1 + i1*i1); A2 = (double)(r2*r2 + i2*i2);
            } else if (am == 1) {
                /* f64 A1, A2! */
                double a1d = a1, a2d = a2;
                A1 = 1+a1d*a1d+a2d*a2d + a1d*(1+a2d) - a2d;
                A2 = 1+a1d*a1d+a2d*a2d - a1d*(1+a2d) - a2d;
            } else {
                /* f32 (1 - 0.5*a2) + 0.5*a1 */
                float r1 = (1.0f - 0.5f*a2) + 0.5f*a1, i1 = s32*(a1 + a2);
                float r2 = (1.0f - 0.5f*a2) - 0.5f*a1, i2 = s32*(a1 - a2);
                A1 = (double)(r1*r1 + i1*i1); A2 = (double)(r2*r2 + i2*i2);
            }

            double s0d = 1.0 + (double)a1 + (double)a2, M0d = s0d*s0d;
            double M1d = A1 * ((double)h1*(double)h1);
            double M2d = A2 * ((double)h2*(double)h2);
            double B1d = M0d - 2.0*M1d + 2.0*M2d;
            double B2d = 2.0*M1d - (4.0/3.0)*M0d - (2.0/3.0)*M2d;
            double sB1 = sqrt(B1d), Wd = 0.5*(s0d + sB1), b1d = 0.5*(s0d - sB1);
            double b0d = 0.5*(Wd + sqrt(Wd*Wd + B2d)), b2d = Wd - b0d;

            int u0 = ulpd((float)b0d, PK20[i].b0), u1 = ulpd((float)b1d, PK20[i].b1), u2 = ulpd((float)b2d, PK20[i].b2);
            if (!u0) ex0++; if (!u1) ex1++; if (!u2) ex2++;
            tot += abs(u0) + abs(u1) + abs(u2);
            if (abs(u0) > maxu) maxu = abs(u0);
            if (abs(u1) > maxu) maxu = abs(u1);
            if (abs(u2) > maxu) maxu = abs(u2);
        }
        R[nr++] = (Res){hm, wm, gm, am, tot, maxu, ex0, ex1, ex2};
    }
    qsort(R, nr, sizeof(Res), cmp_res);
    printf("=== TOP 20 [%s] ===\n", tag);
    for (int k = 0; k < 20; k++)
        printf("  #%2d: hm=%2d wm=%d gm=%d am=%d -> ex=(%2d,%2d,%2d) tot=%4d max=%2d\n",
               k+1, R[k].hm, R[k].wm, R[k].gm, R[k].am, R[k].ex0, R[k].ex1, R[k].ex2, R[k].tot, R[k].maxu);
    return 0;
}
