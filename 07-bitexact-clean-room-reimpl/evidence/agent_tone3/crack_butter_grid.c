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

typedef struct { float f0; int N, k; float a1, a2; const char *nm; } BCase;

static void eval_case(const char *tag, int mode, const BCase *C, int nc) {
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    int tot = 0, ex1 = 0, ex2 = 0, s0_ok = 0, hp_ok = 1;
    int d_lp4_s0_a1 = 0, d_lp4_s0_a2 = 0;
    for (int i = 0; i < nc; i++) {
        float f = C[i].f0; int N = C[i].N, k = C[i].k;
        float a1 = 0, a2 = 0;

        /* w argument variations */
        double w;
        int wmode = mode / 100;
        int sub = mode % 100;
        if (wmode == 0) w = (double)PIf * (double)f / 48000.0;
        else if (wmode == 1) w = (double)(PIf * f / 48000.0f);
        else if (wmode == 2) w = (double)((PIf / 48000.0f) * f);
        else if (wmode == 3) w = (double)f * ((double)PIf / 48000.0);
        else if (wmode == 4) w = (double)(2.0f * PIf * f / 48000.0f) * 0.5;
        else if (wmode == 5) w = (double)((float)(2.0 * PId * (double)f / 48000.0)) * 0.5;
        else if (wmode == 6) w = PId * (double)f / 48000.0;
        else w = (double)(f * (PIf / 48000.0f));

        double K = tan(w);
        double cot = 1.0 / K;
        double c_sin = 2.0 * sin((2*k + 1) * PId / (2.0 * N));
        double c_cos = 2.0 * cos((N - 1 - 2*k) * PId / (2.0 * N));
        double c_sinf = 2.0 * sin((double)(float)((2*k + 1) * PIf / (2.0f * N)));
        double c_sin_pif = 2.0 * sin((2*k + 1) * (double)PIf / (2.0 * N));
        double c_cos_pif = 2.0 * cos((N - 1 - 2*k) * (double)PIf / (2.0 * N));
        double c_f32 = (double)(2.0f * sinf((2*k + 1) * PIf / (2.0f * N)));

        double c = c_sin;
        int cm = (sub / 10);
        int fm = (sub % 10);
        if (cm == 0) c = c_sin;
        else if (cm == 1) c = c_cos;
        else if (cm == 2) c = c_sin_pif;
        else if (cm == 3) c = c_cos_pif;
        else if (cm == 4) c = c_sinf;
        else if (cm == 5) c = c_f32;
        else if (cm == 6) c = (double)(float)c_sin;

        if (fm == 0) {
            double d = 1.0 + c*K + K*K;
            a1 = (float)(2.0 * (K*K - 1.0) / d);
            a2 = (float)((1.0 - c*K + K*K) / d);
        } else if (fm == 1) {
            double d = 1.0 + c*K + K*K;
            double invd = 1.0 / d;
            a1 = (float)(2.0 * (K*K - 1.0) * invd);
            a2 = (float)((1.0 - c*K + K*K) * invd);
        } else if (fm == 2) {
            double K2 = K*K;
            double d = K2 + c*K + 1.0;
            a1 = (float)(2.0 * (K2 - 1.0) / d);
            a2 = (float)((K2 - c*K + 1.0) / d);
        } else if (fm == 3) {
            double d = cot*cot + c*cot + 1.0;
            a1 = (float)(2.0 * (1.0 - cot*cot) / d);
            a2 = (float)((cot*cot - c*cot + 1.0) / d);
        } else if (fm == 4) {
            double d = 1.0 + c*cot + cot*cot;
            double invd = 1.0 / d;
            a1 = (float)(2.0 * (1.0 - cot*cot) * invd);
            a2 = (float)((1.0 - c*cot + cot*cot) * invd);
        } else if (fm == 5) {
            /* RBJ-like sin/cos form! w0 = 2*w */
            double w0 = 2.0 * w;
            double sw = sin(w0), cw = cos(w0);
            double alpha = sw * (c * 0.5);
            double d = 1.0 + alpha;
            a1 = (float)((-2.0 * cw) / d);
            a2 = (float)((1.0 - alpha) / d);
        } else if (fm == 6) {
            /* RBJ-like with invd */
            double w0 = 2.0 * w;
            double sw = sin(w0), cw = cos(w0);
            double alpha = sw * (c * 0.5);
            double invd = 1.0 / (1.0 + alpha);
            a1 = (float)((-2.0 * cw) * invd);
            a2 = (float)((1.0 - alpha) * invd);
        } else if (fm == 7) {
            /* RBJ-like in float32! */
            float w0 = (float)(2.0 * w);
            float sw = sinf(w0), cw = cosf(w0);
            float alpha = sw * (float)(c * 0.5);
            float d = 1.0f + alpha;
            a1 = (-2.0f * cw) / d;
            a2 = (1.0f - alpha) / d;
        } else if (fm == 8) {
            /* s-plane complex pole z = (1 + K*p)/(1 - K*p) in double */
            double th = (cm >= 2 && cm <= 3) ? ((2*k + N + 1) * (double)PIf / (2.0 * N))
                                              : ((2*k + N + 1) * PId / (2.0 * N));
            double pr = K * cos(th), pi_ = K * sin(th);
            double nr = 1.0 + pr, ni = pi_;
            double dr = 1.0 - pr, di = -pi_;
            double dm = dr*dr + di*di;
            double zr = (nr*dr + ni*di)/dm, zi = (ni*dr - nr*di)/dm;
            a1 = (float)(-2.0 * zr);
            a2 = (float)(zr*zr + zi*zi);
        } else if (fm == 9) {
            /* f32 K = (float)tan(w), f64 or f32? test f32 K with f32 d */
            float Kf = (float)K;
            float cf = (float)c;
            float d = 1.0f + cf*Kf + Kf*Kf;
            a1 = 2.0f * (Kf*Kf - 1.0f) / d;
            a2 = (1.0f - cf*Kf + Kf*Kf) / d;
        }

        int u1 = ulpd(a1, C[i].a1);
        int u2 = ulpd(a2, C[i].a2);
        if (u1 == 0) ex1++;
        if (u2 == 0) ex2++;
        if (i != 6) tot += abs(u1) + abs(u2);
        else tot += (abs(u1) > 10 ? 10 : abs(u1)) + abs(u2);
        if (i == 9) { d_lp4_s0_a1 = u1; d_lp4_s0_a2 = u2; if (u1 == 0 && u2 == 0) s0_ok = 1; }
        if (i >= 10 && (u1 != 0 || u2 != 0)) hp_ok = 0;
    }
    if (tot <= 6 || (s0_ok && hp_ok && tot <= 15)) {
        printf("[%s] mode=%03d (w=%d c=%d f=%d): ex=%2d/13,%2d/13 tot=%2d LP4s0=(%d,%d) rest_s2s5=%s\n",
               tag, mode, mode/100, (mode%100)/10, mode%10, ex1, ex2, tot, d_lp4_s0_a1, d_lp4_s0_a2, hp_ok ? "OK" : "NO");
        if (s0_ok && hp_ok && tot <= 15) {
            printf("   diffs:");
            for (int i = 0; i < nc; i++) {
                // quick print in second pass
            }
        }
    }
}

int main(int argc, char **argv) {
    const char *tag = (argc > 1) ? argv[1] : "run";
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    double Kl = tan((double)PIf * 2495.068603515625 / 48000.0);
    double Kh = tan((double)PIf * 76.265411376953125 / 48000.0);
    double c0 = 2*sin(PId/8), c1 = 2*sin(3*PId/8);

    BCase C[13] = {
        {   100.0f, 2, 0, -1.981488466f, 0.981658220f, "LP2_100" },
        {  1000.0f, 2, 0, -1.815341115f, 0.831005573f, "LP2_1k"  },
        {  2495.068603515625f, 2, 0, -1.544002771f, 0.630178154f, "LP2_2495" },
        {  4000.0f, 2, 0, -1.279632330f, 0.477592230f, "LP2_4k"  },
        {  6000.0f, 2, 0, -0.942809045f, 0.333333343f, "LP2_6k"  },
        {  8000.0f, 2, 0, -0.620204031f, 0.240408197f, "LP2_8k"  },
        { 12000.0f, 2, 0,  5.1211079e-8f, 0.171572879f, "LP2_12k" },
        { 16000.0f, 2, 0,  0.620204151f, 0.240408212f, "LP2_16k" },
        {    90.0f, 3, 0, -1.988150239f, 0.988288224f, "HP3_90"  },
        {  2495.068603515625f, 4, 0, (float)(2*(Kl*Kl-1)/(1+c0*Kl+Kl*Kl)), nextafterf((float)((1-c0*Kl+Kl*Kl)/(1+c0*Kl+Kl*Kl)), 10.0f), "LP4_s0" },
        {  2495.068603515625f, 4, 1, (float)(2*(Kl*Kl-1)/(1+c1*Kl+Kl*Kl)), (float)((1-c1*Kl+Kl*Kl)/(1+c1*Kl+Kl*Kl)), "LP4_s1" },
        {    76.265411376953125f, 4, 0, (float)(2*(Kh*Kh-1)/(1+c0*Kh+Kh*Kh)), (float)((1-c0*Kh+Kh*Kh)/(1+c0*Kh+Kh*Kh)), "HP4_s0" },
        {    76.265411376953125f, 4, 1, (float)(2*(Kh*Kh-1)/(1+c1*Kh+Kh*Kh)), (float)((1-c1*Kh+Kh*Kh)/(1+c1*Kh+Kh*Kh)), "HP4_s1" },
    };

    for (int wm = 0; wm <= 7; wm++)
        for (int cm = 0; cm <= 6; cm++)
            for (int fm = 0; fm <= 9; fm++)
                eval_case(tag, wm*100 + cm*10 + fm, C, 13);
    return 0;
}
