#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

int main(void) {
    // Slot 2: LP4 @ 2495.068603515625 Hz; Slot 5: HP4 @ 76.26541137695312 Hz
    // Current stage08_tone3.c: Slot 5 is 0 ULP on both sections!
    // Slot 2 sec0 a2 needs +1 ULP! Let's check what Slot 2 sec0, sec1 and Slot 5 sec0, sec1 give under variants!
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    float f_lp = 2495.068603515625f;
    float f_hp = 76.265411376953125f;
    double fs = 48000.0;

    // Reference from stage08_tone3.c, with Slot 2 sec0 a2 bumped by +1 ULP:
    auto double K_ref_lp = tan(PId * (double)f_lp / fs);
    double c0 = 2.0 * sin(PId / 8.0), c1 = 2.0 * sin(3.0 * PId / 8.0);
    double d0 = 1.0 + c0*K_ref_lp + K_ref_lp*K_ref_lp;
    double d1 = 1.0 + c1*K_ref_lp + K_ref_lp*K_ref_lp;
    float lp_s0_a1 = (float)(2.0*(K_ref_lp*K_ref_lp - 1.0)/d0);
    float lp_s0_a2_cur = (float)((1.0 - c0*K_ref_lp + K_ref_lp*K_ref_lp)/d0);
    float lp_s0_a2 = nextafterf(lp_s0_a2_cur, 10.0f); // +1 ULP!
    float lp_s1_a1 = (float)(2.0*(K_ref_lp*K_ref_lp - 1.0)/d1);
    float lp_s1_a2 = (float)((1.0 - c1*K_ref_lp + K_ref_lp*K_ref_lp)/d1);

    double K_ref_hp = tan(PId * (double)f_hp / fs);
    double hd0 = 1.0 + c0*K_ref_hp + K_ref_hp*K_ref_hp;
    double hd1 = 1.0 + c1*K_ref_hp + K_ref_hp*K_ref_hp;
    float hp_s0_a1 = (float)(2.0*(K_ref_hp*K_ref_hp - 1.0)/hd0);
    float hp_s0_a2 = (float)((1.0 - c0*K_ref_hp + K_ref_hp*K_ref_hp)/hd0);
    float hp_s1_a1 = (float)(2.0*(K_ref_hp*K_ref_hp - 1.0)/hd1);
    float hp_s1_a2 = (float)((1.0 - c1*K_ref_hp + K_ref_hp*K_ref_hp)/hd1);

    printf("Target LP4 sec0 a2 = %.9f (cur=%.9f, double=%.15f)\n",
           lp_s0_a2, lp_s0_a2_cur, (1.0 - c0*K_ref_lp + K_ref_lp*K_ref_lp)/d0);
    printf("Midpoint between cur and target: %.15f\n", 0.5*((double)lp_s0_a2_cur + (double)lp_s0_a2));

    // Check variants:
    // 1. K = tanf(PIf * f / 48000.0f) in float32, rest double vs float
    // 2. analog poles p_k = exp(j*(pi/2 + (2k+1)*pi/(2N))), bilinear s = (1-z^-1)/(1+z^-1) * 1/K
    // 3. cot(pi*f/fs) = 1/tan(pi*f/fs)
    // 4. Q = 1 / (2*sin((2k+1)*pi/(2N))) or 1 / (2*cos((2k+1)*pi/(2N)))
    // 5. w0 = 2*pi*f/fs, alpha = sin(w0)/(2*Q), RBJ poles!
    for (int m = 0; m < 10; m++) {
        float out_lp[4], out_hp[4];
        for (int is_hp = 0; is_hp < 2; is_hp++) {
            float f = is_hp ? f_hp : f_lp;
            float *o = is_hp ? out_hp : out_lp;
            for (int k = 0; k < 2; k++) {
                float a1=0, a2=0;
                if (m == 0) { // pure f32 tanf + f32 bilinear
                    float K = tanf(PIf * f / 48000.0f);
                    float c = 2.0f * sinf((2*k+1)*PIf / 8.0f);
                    float d = 1.0f + c*K + K*K;
                    a1 = 2.0f*(K*K - 1.0f)/d;
                    a2 = (1.0f - c*K + K*K)/d;
                } else if (m == 1) { // f32 cotf = 1/tanf
                    float C = 1.0f / tanf(PIf * f / 48000.0f);
                    float c = 2.0f * sinf((2*k+1)*PIf / 8.0f);
                    float d = 1.0f + c*C + C*C;
                    a1 = 2.0f*(1.0f - C*C)/d;
                    a2 = (1.0f - c*C + C*C)/d;
                } else if (m == 2) { // f64 cot = 1/tan
                    double C = 1.0 / tan(PId * (double)f / fs);
                    double c = 2.0 * sin((2*k+1)*PId / 8.0);
                    double d = 1.0 + c*C + C*C;
                    a1 = (float)(2.0*(1.0 - C*C)/d);
                    a2 = (float)((1.0 - c*C + C*C)/d);
                } else if (m == 3) { // f32 RBJ: w0=2*pi*f/fs, Q=1/(2*sin)
                    float w0 = 2.0f * PIf * f / 48000.0f;
                    float Q = 1.0f / (2.0f * sinf((2*k+1)*PIf / 8.0f));
                    float al = sinf(w0) / (2.0f * Q);
                    float a0 = 1.0f + al;
                    a1 = (-2.0f * cosf(w0)) / a0;
                    a2 = (1.0f - al) / a0;
                } else if (m == 4) { // f64 RBJ: w0=2*pi*f/fs, Q=1/(2*sin)
                    double w0 = 2.0 * PId * (double)f / fs;
                    double Q = 1.0 / (2.0 * sin((2*k+1)*PId / 8.0));
                    double al = sin(w0) / (2.0 * Q);
                    double a0 = 1.0 + al;
                    a1 = (float)((-2.0 * cos(w0)) / a0);
                    a2 = (float)((1.0 - al) / a0);
                } else if (m == 5) { // f32 K=tanf, c=2*cos((2*(1-k)+1)*pi/8)
                    float K = tanf(PIf * f / 48000.0f);
                    float c = 2.0f * cosf((2*(1-k)+1)*PIf / 8.0f);
                    float d = 1.0f + c*K + K*K;
                    a1 = 2.0f*(K*K - 1.0f)/d;
                    a2 = (1.0f - c*K + K*K)/d;
                } else if (m == 6) { // f32 K=tanf, f64 rest
                    double K = (double)tanf(PIf * f / 48000.0f);
                    double c = 2.0 * sin((2*k+1)*PId / 8.0);
                    double d = 1.0 + c*K + K*K;
                    a1 = (float)(2.0*(K*K - 1.0)/d);
                    a2 = (float)((1.0 - c*K + K*K)/d);
                } else if (m == 7) { // f32 analog pole bilinear: p = -K*sin + j*K*cos, z = (1+p)/(1-p)
                    float K = tanf(PIf * f / 48000.0f);
                    float th = (2*k+1)*PIf / 8.0f;
                    float pr = -K * sinf(th), pi_ = K * cosf(th);
                    float den = (1.0f - pr)*(1.0f - pr) + pi_*pi_;
                    float zr = (1.0f - pr*pr - pi_*pi_) / den;
                    float zi = (2.0f * pi_) / den;
                    a1 = -2.0f * zr;
                    a2 = zr*zr + zi*zi;
                } else if (m == 8) { // f64 analog pole bilinear
                    double K = tan(PId * (double)f / fs);
                    double th = (2*k+1)*PId / 8.0;
                    double pr = -K * sin(th), pi_ = K * cos(th);
                    double den = (1.0 - pr)*(1.0 - pr) + pi_*pi_;
                    double zr = (1.0 - pr*pr - pi_*pi_) / den;
                    double zi = (2.0 * pi_) / den;
                    a1 = (float)(-2.0 * zr);
                    a2 = (float)(zr*zr + zi*zi);
                } else if (m == 9) { // f32 RBJ with w0=2*PIf*(f/48000.0f), c = sinf(w0)*sinf(th)
                    float w0 = 2.0f * PIf * (f / 48000.0f);
                    float al = sinf(w0) * sinf((2*k+1)*PIf / 8.0f);
                    float a0 = 1.0f + al;
                    a1 = (-2.0f * cosf(w0)) / a0;
                    a2 = (1.0f - al) / a0;
                }
                o[k*2+0] = a1; o[k*2+1] = a2;
            }
        }
        printf("m=%d: LP4=(%+2d,%+2d | %+2d,%+2d)  HP4=(%+2d,%+2d | %+2d,%+2d)\n", m,
               ulpd(out_lp[0], lp_s0_a1), ulpd(out_lp[1], lp_s0_a2),
               ulpd(out_lp[2], lp_s1_a1), ulpd(out_lp[3], lp_s1_a2),
               ulpd(out_hp[0], hp_s0_a1), ulpd(out_hp[1], hp_s0_a2),
               ulpd(out_hp[2], hp_s1_a1), ulpd(out_hp[3], hp_s1_a2));
    }
    return 0;
}
