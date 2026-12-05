
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

static void run_bqm(const double *coeffs, size_t n_sec, float *out, size_t n) {
    double *c4 = (double *)malloc(n_sec * 4 * 5 * sizeof(double));
    for (size_t s = 0; s < n_sec; s++)
        for (int ch = 0; ch < 4; ch++)
            for (int j = 0; j < 5; j++) c4[(s*4 + ch)*5 + j] = coeffs[s*5 + j];
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)n_sec, 4);
    float *in0 = (float *)calloc(n, sizeof(float));
    float *o0 = (float *)calloc(n, sizeof(float));
    float *o1 = (float *)calloc(n, sizeof(float));
    float *o2 = (float *)calloc(n, sizeof(float));
    float *o3 = (float *)calloc(n, sizeof(float));
    in0[0] = 1.0f;
    const float *ins[4] = { in0, in0, in0, in0 };
    float *outs[4] = { o0, o1, o2, o3 };
    vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)n);
    memcpy(out, o0, n * sizeof(float));
    free(in0); free(o0); free(o1); free(o2); free(o3); free(c4);
    vDSP_biquadm_DestroySetup(setup);
}

static int count_diffs(const float *a, const float *b, size_t n) {
    int d = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua != ub) d++;
    }
    return d;
}

// Test: compute a1, a2 in f64->f32 vs f32, then normalize b0 using (1+a1+a2)/4 in f32 vs f64!
// ALSO test: what if vDSP_biquadm_CreateSetup gets f32 coeffs that were constructed by:
//   1) analog poles s_k -> bilinear z_k = (1 + s_k/2fs) / (1 - s_k/2fs) -> a1 = -2*Re(z_k), a2 = |z_k|^2
//   2) OR standard bilinear from (b0,b1,b2) = (1, 2, 1) * gain, where gain = (1 + a1 + a2)/4 in f32!
//   3) OR 2nd-order section from poles z_k with f32 a1, a2 and f32 (1 + (a1 + a2)) / 4 vs ((1 + a1) + a2) / 4!
void test_norm(float fc, int is_hp, const float *ref, size_t n) {
    float out[512];
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    double fs = 48000.0;
    double K = tan(PId * (double)fc / fs);
    double K2 = K * K;

    // A: f64 a1,a2 -> cast to f32 -> b0 = ((1.0f + a1) + a2) * 0.25f  (for HP: ((1.0f - a1) + a2) * 0.25f)
    {
        double c[10];
        for (int k = 0; k < 2; k++) {
            double d = 2.0 * sin(PId * (2*k+1) / 8.0);
            double a0 = 1.0 + d*K + K2;
            float a1 = (float)(2.0 * (K2 - 1.0) / a0);
            float a2 = (float)((1.0 - d*K + K2) / a0);
            float b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a1) + a2) * 0.25f);
            float b1 = is_hp ? (-2.0f * b0) : (2.0f * b0);
            c[k*5+0] = b0; c[k*5+1] = b1; c[k*5+2] = b0; c[k*5+3] = a1; c[k*5+4] = a2;
        }
        run_bqm(c, 2, out, n);
        printf("  A f64->f32 a1,a2, ((1+-a1)+a2)/4 : diffs=%3d b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // B: f64 a1,a2 -> cast to f32 -> b0 = (1.0f + (a1 + a2)) * 0.25f
    {
        double c[10];
        for (int k = 0; k < 2; k++) {
            double d = 2.0 * sin(PId * (2*k+1) / 8.0);
            double a0 = 1.0 + d*K + K2;
            float a1 = (float)(2.0 * (K2 - 1.0) / a0);
            float a2 = (float)((1.0 - d*K + K2) / a0);
            float b0 = is_hp ? ((1.0f + (-a1 + a2)) * 0.25f) : ((1.0f + (a1 + a2)) * 0.25f);
            float b1 = is_hp ? (-2.0f * b0) : (2.0f * b0);
            c[k*5+0] = b0; c[k*5+1] = b1; c[k*5+2] = b0; c[k*5+3] = a1; c[k*5+4] = a2;
        }
        run_bqm(c, 2, out, n);
        printf("  B f64->f32 a1,a2, (1+(+-a1+a2))/4: diffs=%3d b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // C: f64 a1,a2 -> f64 (1+-a1+a2)/4 -> cast to f32 (same as K^2/a0)
    // D: WAIT! What if b0 is computed via f32 GAIN across ALL sections, OR f32 pole-zero in z-plane (1-z_k)(1-z_k*)?!
    // Wait: (1 - z_k)(1 - z_k*) = 1 - 2*Re(z_k) + |z_k|^2 = 1 + a1 + a2!
    // What if z_k is computed in f64: z = (1 + p) / (1 - p), then cast to complex<float>, then a1=-2*re, a2=re*re+im*im, b0=((1-re)^2+im^2)/4?!
    {
        double c[10];
        for (int k = 0; k < 2; k++) {
            double th = PId * (2*k+1) / 8.0;
            double pr = -sin(th) * K, pi = cos(th) * K;
            double den = (1.0 - pr)*(1.0 - pr) + pi*pi;
            float zr = (float)((1.0 - pr*pr - pi*pi) / den);
            float zi = (float)((2.0 * pi) / den);
            float a1 = -2.0f * zr;
            float a2 = zr*zr + zi*zi;
            float b0 = is_hp ? (((1.0f + zr)*(1.0f + zr) + zi*zi) * 0.25f) : (((1.0f - zr)*(1.0f - zr) + zi*zi) * 0.25f);
            float b1 = is_hp ? (-2.0f * b0) : (2.0f * b0);
            c[k*5+0] = b0; c[k*5+1] = b1; c[k*5+2] = b0; c[k*5+3] = a1; c[k*5+4] = a2;
        }
        run_bqm(c, 2, out, n);
        printf("  D f64->f32 z, ((1-+zr)^2+zi^2)/4 : diffs=%3d b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // E: What if b0 is normalized by evaluating |H(z=1)| in f32 AFTER forming [1, 2, 1, a1, a2], i.e. g = (1+a1+a2)/(b0+b1+b2) in f32?!
    // Wait: if b = [1, 2, 1], b0+b1+b2 = 4.0f, exact power of 2!
    // What if a1, a2 are computed in f32 using w0 = 2*PIf*fc/48000.0f and bilinear/RBJ, THEN b0 = (1+a1+a2)/4?
    {
        float w = 2.0f * PIf * fc / 48000.0f;
        float cw = cosf(w), sw = sinf(w);
        double c[10];
        for (int k = 0; k < 2; k++) {
            float alpha = sw * sinf(PIf * (2*k+1) / 8.0f);
            float a0 = 1.0f + alpha;
            float a1 = (-2.0f * cw) / a0;
            float a2 = (1.0f - alpha) / a0;
            float b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a1) + a2) * 0.25f);
            float b1 = is_hp ? (-2.0f * b0) : (2.0f * b0);
            c[k*5+0] = b0; c[k*5+1] = b1; c[k*5+2] = b0; c[k*5+3] = a1; c[k*5+4] = a2;
        }
        run_bqm(c, 2, out, n);
        printf("  E RBJ f32 a1,a2 -> (1+-a1+a2)/4  : diffs=%3d b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // F: What if vDSP_biquadm uses f32 b, a from standard s->z bilinear with f32 a0, a1, a2, b0, b1, b2 WITHOUT FMA (-ffp-contract=off)?
    // Wait: in A above, check what (1.0f + a1) + a2 gave!
    // G: WAIT A SECOND! What if Tone3 uses 3-point magnitude matching OR frequency-domain normalization for LPF/HPF too?! No, LPF has zeros at z=-1 (b=[b0, 2b0, b0])!
    // H: Check f32 K = tanf(PIf*fc/48000.0f), f32 c = 2*cosf(...), f32 a1, a2 -> f32 ((1+-a1)+a2)*0.25f!
    {
        float Kf = tanf(PIf * fc / 48000.0f);
        float Kf2 = Kf * Kf;
        double c[10];
        for (int k = 0; k < 2; k++) {
            float d = 2.0f * sinf(PIf * (2*k+1) / 8.0f);
            float a0 = 1.0f + d*Kf + Kf2;
            float a1 = 2.0f * (Kf2 - 1.0f) / a0;
            float a2 = (1.0f - d*Kf + Kf2) / a0;
            float b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a1) + a2) * 0.25f);
            float b1 = is_hp ? (-2.0f * b0) : (2.0f * b0);
            c[k*5+0] = b0; c[k*5+1] = b1; c[k*5+2] = b0; c[k*5+3] = a1; c[k*5+4] = a2;
        }
        run_bqm(c, 2, out, n);
        printf("  H tanf f32 a1,a2 -> ((1+-a1)+a2)/4: diffs=%3d b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
}
