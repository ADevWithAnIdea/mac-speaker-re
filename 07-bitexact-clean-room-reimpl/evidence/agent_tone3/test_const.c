
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int run2_cmp(const double c[10], const float *ref, size_t n, uint32_t *b0_out) {
    double c4[40];
    for (int s = 0; s < 2; s++)
        for (int ch = 0; ch < 4; ch++)
            for (int j = 0; j < 5; j++) c4[(s*4 + ch)*5 + j] = c[s*5 + j];
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c4, 2, 4);
    float in0[512] = {0}, o0[512], o1[512], o2[512], o3[512];
    in0[0] = 1.0f;
    const float *ins[4] = { in0, in0, in0, in0 };
    float *outs[4] = { o0, o1, o2, o3 };
    vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)n);
    vDSP_biquadm_DestroySetup(setup);
    memcpy(b0_out, &o0[0], 4);
    int d = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &o0[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) d++;
    }
    return d;
}

// Constantinides digital LP-to-LP / LP-to-HP on prototype at fc = fs/4 (K=1):
// Prototype biquad: B(z) = b0_p*(1 + 2*z^-1 + z^-2), A(z) = 1 + a2_p*z^-2
//   where d = 2*sin(pi*(2k+1)/8), a0_p = 2 + d, b0_p = 1/a0_p, a2_p = (2 - d)/a0_p.
// LP-to-LP: z^-1 -> (z^-1 - alpha) / (1 - alpha*z^-1), alpha = (1 - K)/(1 + K) = cos(w) / (1 + sin(w)) = (1 - tan(w/2))/(1 + tan(w/2))
//   B_new(z) = b0_p * ((1 - alpha)^2) * (1 + 2*z^-1 + z^-2)
//   A_new(z) = (1 - alpha*z^-1)^2 + a2_p * (z^-1 - alpha)^2
//            = (1 + a2_p*alpha^2) - 2*alpha*(1 + a2_p)*z^-1 + (alpha^2 + a2_p)*z^-2
// LP-to-HP: z^-1 -> -(z^-1 + alpha) / (1 + alpha*z^-1)  (Wait: with alpha = (K-1)/(K+1) = -alpha_lp, so 1 - alpha_hp = 1 + alpha_lp!)
//   B_new(z) = b0_p * ((1 + alpha)^2) * (1 - 2*z^-1 + z^-2)
//   A_new(z) = (1 + alpha*z^-1)^2 + a2_p * (z^-1 + alpha)^2  [Wait: for HP, z^-1 -> -(z^-1 - alpha_lp)/(1 - alpha_lp*z^-1)? Let's check!]
//   At z=1 (DC): -(1 - alpha)/(1 - alpha) = -1 (zero of LPF)!
//   At z=-1 (Nyq): -(-1 - alpha)/(1 + alpha) = +1 (DC of LPF)!
//   At z=j*exp(...): -(e^-jw - alpha)/(1 - alpha*e^-jw) has phase pi - (phase of LP) -> wait:
//   For HP: z^-1 -> -(z^-1 - alpha)/(1 - alpha*z^-1) gives:
//     1 + 2*z^-1 + z^-2 -> ((1 - alpha*z^-1) - (z^-1 - alpha))^2 = (1 + alpha)^2 * (1 - z^-1)^2!
//     1 + a2_p*z^-2 -> (1 - alpha*z^-1)^2 + a2_p*(z^-1 - alpha)^2 = SAME A_new(z) AS LPF!!
void test_const(float fc, int is_hp, const float *ref) {
    const float PIf = 3.14159265358979323846f;
    uint32_t ref0; memcpy(&ref0, &ref[0], 4);

    for (int am = 0; am < 4; am++) {
        float alpha;
        if (am == 0) {
            float K = tanf(PIf * fc / 48000.0f);
            alpha = (1.0f - K) / (1.0f + K);
        } else if (am == 1) {
            float w = 2.0f * PIf * fc / 48000.0f;
            alpha = sinf(0.5f*(0.5f*PIf - w)) / sinf(0.5f*(0.5f*PIf + w));
        } else if (am == 2) {
            float w = 2.0f * PIf * fc / 48000.0f;
            alpha = cosf(w) / (1.0f + sinf(w));
        } else {
            float K = tanf(PIf * (fc / 48000.0f));
            alpha = (1.0f - K) / (1.0f + K);
        }
        double c[10];
        for (int k = 0; k < 2; k++) {
            float d = 2.0f * sinf(PIf * (float)(2*k+1) / 8.0f);
            float b0_p = 1.0f / (2.0f + d);
            float a2_p = (2.0f - d) / (2.0f + d);
            float a0 = 1.0f + a2_p * alpha * alpha;
            float a1 = -2.0f * alpha * (1.0f + a2_p) / a0;
            float a2 = (alpha * alpha + a2_p) / a0;
            float g = is_hp ? (1.0f + alpha) : (1.0f - alpha);
            float b0 = b0_p * g * g / a0;
            c[k*5+0] = b0; c[k*5+1] = (is_hp ? -2.0f : 2.0f) * b0; c[k*5+2] = b0;
            c[k*5+3] = a1; c[k*5+4] = a2;
        }
        uint32_t o0;
        int diffs = run2_cmp(c, ref, 512, &o0);
        printf("  am=%d: diffs=%3d b0_ulp=%+4d\n", am, diffs, (int)o0 - (int)ref0);
    }
}
