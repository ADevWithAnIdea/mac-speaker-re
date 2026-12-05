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

static void check(const char *name, const BCase *C, float a1[13], float a2[13]) {
    int ex1 = 0, ex2 = 0, tot = 0, lp4ok = 1;
    int u1[13], u2[13];
    for (int i = 0; i < 13; i++) {
        u1[i] = ulpd(a1[i], C[i].a1);
        u2[i] = ulpd(a2[i], C[i].a2);
        if (u1[i] == 0) ex1++;
        if (u2[i] == 0) ex2++;
        if (i != 6) tot += abs(u1[i]) + abs(u2[i]);
        else tot += (abs(u1[i]) > 20 ? 20 : abs(u1[i])) + abs(u2[i]);
        if (i >= 9 && (u1[i] != 0 || u2[i] != 0)) lp4ok = 0;
    }
    if (tot <= 10 || (lp4ok && tot <= 16) || ex1 + ex2 >= 18) {
        printf("ex=%2d,%2d tot=%2d s2s5=%s | %s\n", ex1, ex2, tot, lp4ok ? "OK" : "--", name);
        printf("   ");
        for (int i = 0; i < 13; i++) if (u1[i] || u2[i]) printf("%s(%d,%d) ", C[i].nm, u1[i], u2[i]);
        printf("\n");
    }
}

int main(void) {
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

    float a1[13], a2[13];

    /* 1. Two-stage bilinear: wp = 2*fs*tan(w), in f32 (from f64 tan) and f64 */
    for (int wp_mode = 0; wp_mode < 6; wp_mode++) {
        for (int c_mode = 0; c_mode < 3; c_mode++) {
            for (int f32_poly = 0; f32_poly < 3; f32_poly++) {
                char buf[160];
                for (int i = 0; i < 13; i++) {
                    double f = C[i].f0; int N = C[i].N, k = C[i].k;
                    double fs = 48000.0, c2 = 2.0 * fs;
                    double w = (wp_mode % 3 == 0) ? ((double)PIf * f / fs)
                             : (wp_mode % 3 == 1) ? ((double)(PIf * (float)f / 48000.0f))
                                                  : (PId * f / fs);
                    double wp = (wp_mode < 3) ? (c2 * tan(w)) : (double)(float)(c2 * tan(w));
                    double c = (c_mode == 0) ? (2.0 * sin((2*k+1)*PId/(2.0*N)))
                             : (c_mode == 1) ? (2.0 * sin((2*k+1)*(double)PIf/(2.0*N)))
                                             : (double)(2.0f * sinf((2*k+1)*PIf/(2.0f*N)));
                    if (f32_poly == 0) {
                        float wpf = (float)wp, c2f = (float)c2, cf = (float)c;
                        float d = c2f*c2f + cf*wpf*c2f + wpf*wpf;
                        a1[i] = 2.0f * (wpf*wpf - c2f*c2f) / d;
                        a2[i] = (c2f*c2f - cf*wpf*c2f + wpf*wpf) / d;
                    } else if (f32_poly == 1) {
                        double d = c2*c2 + c*wp*c2 + wp*wp;
                        float d_f = (float)d;
                        a1[i] = (float)(2.0 * (wp*wp - c2*c2)) / d_f;
                        a2[i] = (float)(c2*c2 - c*wp*c2 + wp*wp) / d_f;
                    } else {
                        double d = c2*c2 + c*wp*c2 + wp*wp;
                        a1[i] = (float)(2.0 * (wp*wp - c2*c2) / d);
                        a2[i] = (float)((c2*c2 - c*wp*c2 + wp*wp) / d);
                    }
                }
                snprintf(buf, sizeof(buf), "wp_bilin wp=%d c=%d poly=%d", wp_mode, c_mode, f32_poly);
                check(buf, C, a1, a2);
            }
        }
    }

    /* 2. f64 numerator/denominator cast to float32 BEFORE division! */
    for (int wm = 0; wm < 3; wm++) {
        for (int cm = 0; cm < 4; cm++) {
            for (int variant = 0; variant < 8; variant++) {
                char buf[160];
                for (int i = 0; i < 13; i++) {
                    double f = C[i].f0; int N = C[i].N, k = C[i].k;
                    double w = (wm == 0) ? ((double)PIf * f / 48000.0)
                             : (wm == 1) ? ((double)(PIf * (float)f / 48000.0f))
                                         : (PId * f / 48000.0);
                    double K = tan(w), g = 1.0 / K;
                    double c = (cm == 0) ? (2.0 * sin((2*k+1)*PId/(2.0*N)))
                             : (cm == 1) ? (2.0 * sin((2*k+1)*(double)PIf/(2.0*N)))
                             : (cm == 2) ? (double)(2.0f * sinf((2*k+1)*PIf/(2.0f*N)))
                                         : (double)(float)(2.0 * sin((2*k+1)*PId/(2.0*N)));
                    if (variant == 0) {
                        /* cast d, n1, n2 to float then divide! */
                        float df = (float)(1.0 + c*K + K*K);
                        a1[i] = (float)(2.0*(K*K - 1.0)) / df;
                        a2[i] = (float)(1.0 - c*K + K*K) / df;
                    } else if (variant == 1) {
                        float df = (float)(g*g + c*g + 1.0);
                        a1[i] = (float)(2.0*(1.0 - g*g)) / df;
                        a2[i] = (float)(g*g - c*g + 1.0) / df;
                    } else if (variant == 2) {
                        /* cast invd = (float)(1/d) then multiply! */
                        float invd = (float)(1.0 / (1.0 + c*K + K*K));
                        a1[i] = (float)(2.0*(K*K - 1.0)) * invd;
                        a2[i] = (float)(1.0 - c*K + K*K) * invd;
                    } else if (variant == 3) {
                        float invd = (float)(1.0 / (g*g + c*g + 1.0));
                        a1[i] = (float)(2.0*(1.0 - g*g)) * invd;
                        a2[i] = (float)(g*g - c*g + 1.0) * invd;
                    } else if (variant == 4) {
                        /* b0 computed first, then a1, a2 via b0! */
                        /* a0 = 1/(K^2) + c/K + 1 = g^2 + c*g + 1; b0 = 1/a0 */
                        float b0 = (float)(1.0 / (g*g + c*g + 1.0));
                        a1[i] = 2.0f * (1.0f - (float)(g*g)) * b0;
                        a2[i] = ((float)(g*g) - (float)(c*g) + 1.0f) * b0;
                    } else if (variant == 5) {
                        /* K2 = (float)(K*K), cK = (float)(c*K) */
                        float K2 = (float)(K*K), cK = (float)(c*K);
                        float d = 1.0f + cK + K2;
                        a1[i] = 2.0f * (K2 - 1.0f) / d;
                        a2[i] = (1.0f - cK + K2) / d;
                    } else if (variant == 6) {
                        /* g2 = (float)(g*g), cg = (float)(c*g) */
                        float g2 = (float)(g*g), cg = (float)(c*g);
                        float d = g2 + cg + 1.0f;
                        a1[i] = 2.0f * (1.0f - g2) / d;
                        a2[i] = (g2 - cg + 1.0f) / d;
                    } else if (variant == 7) {
                        /* RBJ double sin/cos, cast to float before divide */
                        double w0 = 2.0 * w;
                        double alpha = sin(w0) * (0.5 * c);
                        float df = (float)(1.0 + alpha);
                        a1[i] = (float)(-2.0 * cos(w0)) / df;
                        a2[i] = (float)(1.0 - alpha) / df;
                    }
                }
                snprintf(buf, sizeof(buf), "f64_to_f32 wm=%d cm=%d var=%d", wm, cm, variant);
                check(buf, C, a1, a2);
            }
        }
    }

    /* 3. Complex pole bilinear in float32 vs double:
     *    Remember: p_k = exp(i * pi * (2k+N+1)/(2N)) = -sin(phi) + i*cos(phi), phi = (2k+1)*pi/(2N)
     *    s_k = K * p_k (LP) or p_k / K (HP)
     *    z_k = (1 + s_k) / (1 - s_k) = (g + p_k) / (g - p_k)
     */
    for (int wm = 0; wm < 3; wm++) {
        for (int variant = 0; variant < 10; variant++) {
            char buf[160];
            for (int i = 0; i < 13; i++) {
                double f = C[i].f0; int N = C[i].N, k = C[i].k;
                double w = (wm == 0) ? ((double)PIf * f / 48000.0)
                         : (wm == 1) ? ((double)(PIf * (float)f / 48000.0f))
                                     : (PId * f / 48000.0);
                double K = tan(w), g = 1.0 / K;
                double phi = (2*k + 1) * PId / (2.0 * N);
                double pr = -sin(phi), pi_ = cos(phi);
                if (variant == 0) {
                    /* f32 pr, pi, f64 g -> f64 z -> f32 a1, a2 */
                    double prd = (float)pr, pid = (float)pi_;
                    double dr = g - prd, di = -pid, dm = dr*dr + di*di;
                    double zr = ((g+prd)*dr + pid*di)/dm, zi = (pid*dr - (g+prd)*di)/dm;
                    a1[i] = (float)(-2.0 * zr); a2[i] = (float)(zr*zr + zi*zi);
                } else if (variant == 1) {
                    /* f64 z, cast zr, zi to f32, then a1=-2*zr, a2=zr*zr+zi*zi */
                    double dr = 1.0 - K*pr, di = -K*pi_, dm = dr*dr + di*di;
                    float zr = (float)(((1.0+K*pr)*dr + (K*pi_)*di)/dm);
                    float zi = (float)(((K*pi_)*dr - (1.0+K*pr)*di)/dm);
                    a1[i] = -2.0f * zr; a2[i] = zr*zr + zi*zi;
                } else if (variant == 2) {
                    /* f64 s -> f32 sr, si -> f32 z = (1+s)/(1-s) -> f32 a1, a2 */
                    float sr = (float)(K * pr), si = (float)(K * pi_);
                    float nr = 1.0f + sr, ni = si;
                    float dr = 1.0f - sr, di = -si;
                    float dm = dr*dr + di*di;
                    float zr = (nr*dr + ni*di) / dm;
                    float zi = (ni*dr - nr*di) / dm;
                    a1[i] = -2.0f * zr; a2[i] = zr*zr + zi*zi;
                } else if (variant == 3) {
                    /* f64 K -> f32 s = K * (float)p -> f32 z via (1-sr*sr-si*si)/dm */
                    float sr = (float)(K * pr), si = (float)(K * pi_);
                    float dr = 1.0f - sr, dm = dr*dr + si*si;
                    float zr = (1.0f - sr*sr - si*si) / dm;
                    float zi = (2.0f * si) / dm;
                    a1[i] = -2.0f * zr; a2[i] = zr*zr + zi*zi;
                } else if (variant == 4) {
                    /* f64 s -> f64 z -> polar (r, theta) in f32 -> a1 = -2*r*cos(th), a2 = r*r */
                    double dr = 1.0 - K*pr, di = -K*pi_, dm = dr*dr + di*di;
                    double zr = ((1.0+K*pr)*dr + (K*pi_)*di)/dm;
                    double zi = ((K*pi_)*dr - (1.0+K*pr)*di)/dm;
                    float r = (float)hypot(zr, zi);
                    float th = (float)atan2(zi, zr);
                    a1[i] = -2.0f * r * cosf(th);
                    a2[i] = r * r;
                } else if (variant == 5) {
                    /* f32 g = (float)(1/K), f32 z = (g+p)/(g-p) with f32 pr=-sinf, pi=cosf */
                    float gf = (float)g;
                    float prf = -sinf((float)phi), pif = cosf((float)phi);
                    float nr = gf + prf, ni = pif;
                    float dr = gf - prf, di = -pif;
                    float dm = dr*dr + di*di;
                    float zr = (nr*dr + ni*di)/dm, zi = (ni*dr - nr*di)/dm;
                    a1[i] = -2.0f * zr; a2[i] = zr*zr + zi*zi;
                } else if (variant == 6) {
                    /* f32 direct from f64 z: r^2 = |1+s|^2 / |1-s|^2 in f32! */
                    float sr = (float)(K * pr), si = (float)(K * pi_);
                    float n2 = (1.0f + sr)*(1.0f + sr) + si*si;
                    float d2 = (1.0f - sr)*(1.0f - sr) + si*si;
                    a1[i] = -2.0f * (1.0f - sr*sr - si*si) / d2;
                    a2[i] = n2 / d2;
                } else if (variant == 7) {
                    /* f32 from f64 w, c = 2*cos(th) in f32 with exact a0 = (g+1)^2? no, standard:
                       Q = 1/c, K = tan(w), a1, a2 via f32 Q */
                    float Qf = 1.0f / (2.0f * sinf((2*k+1)*PIf/(2.0f*N)));
                    double d = 1.0 + K / (double)Qf + K*K;
                    a1[i] = (float)(2.0 * (K*K - 1.0) / d);
                    a2[i] = (float)((1.0 - K / (double)Qf + K*K) / d);
                } else if (variant == 8) {
                    /* Q = 1 / (2*sin(phi)) in f64, then float32 Q */
                    float Qf = (float)(1.0 / (2.0 * sin(phi)));
                    double d = 1.0 + K / (double)Qf + K*K;
                    a1[i] = (float)(2.0 * (K*K - 1.0) / d);
                    a2[i] = (float)((1.0 - K / (double)Qf + K*K) / d);
                } else if (variant == 9) {
                    /* Q = 1 / (2*cos((N-1-2k)*pi/(2N))) in f32, RBJ f64 */
                    float Qf = (float)(1.0 / (2.0 * cos((N - 1 - 2*k) * PId / (2.0 * N))));
                    double w0 = 2.0 * w;
                    double alpha = sin(w0) / (2.0 * (double)Qf);
                    double d = 1.0 + alpha;
                    a1[i] = (float)(-2.0 * cos(w0) / d);
                    a2[i] = (float)((1.0 - alpha) / d);
                }
            }
            snprintf(buf, sizeof(buf), "cplx wm=%d var=%d", wm, variant);
            check(buf, C, a1, a2);
        }
    }
    return 0;
}
