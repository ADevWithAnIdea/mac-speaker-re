
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

void test_vdsp_blend(const float *g_ref, uint32_t gt_u, int N) {
    float w48[48], w48_rev[48];
    for (int i = 0; i < 48; i++) w48[i] = (float)sin(M_PI * (double)(i + 1) / 49.0);
    float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    for (int i = 0; i < 48; i++) w48_rev[47 - i] = w48[i];
    double k50 = tan(M_PI * 50.0 / 48000.0);
    float b0 = (float)(k50 / (1.0 + k50));
    float a1 = (float)((k50 - 1.0) / (1.0 + k50));
    double hd[8], C1d[8]; double z1d = 0.0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b0 * xi - (double)a1 * out;
        hd[i] = out;
    }
    C1d[0] = 1.0; for (int i = 1; i < 8; i++) C1d[i] = -(double)a1 * C1d[i-1];
    float H[8], C1[8];
    for (int i = 0; i < 8; i++) { H[i] = (float)hd[i]; C1[i] = (float)C1d[i]; }

    float *g_in = (float*)malloc(N * sizeof(float));
    float *gf = (float*)malloc(N * sizeof(float));
    float *gs = (float*)malloc(N * sizeof(float));
    float *r  = (float*)malloc(N * sizeof(float));
    float *r2 = (float*)malloc(N * sizeof(float));
    float *om = (float*)malloc(N * sizeof(float));
    float *out = (float*)malloc(N * sizeof(float));

    for (int du = -2; du <= 2; du++) {
        float gt = u2f(gt_u + du);
        for (int i = 0; i < 2048; i++) g_in[i] = 1.0f;
        for (int i = 2048; i < N; i++) g_in[i] = gt;
        float hist[47 + 512];
        for (int i = 0; i < 47; i++) hist[i] = 1.0f;
        float z1 = 0.0f;
        for (int pos = 0; pos < N; pos += 512) {
            memcpy(hist + 47, g_in + pos, 512 * sizeof(float));
            vDSP_conv(hist, 1, w48_rev, 1, gf + pos, 1, 512, 48);
            memcpy(hist, hist + 512, 47 * sizeof(float));
            for (int i = 0; i < 512; i += 8) {
                const float *xb = gf + pos + i;
                float *yb = gs + pos + i;
                for (int k = 0; k < 4; k++) {
                    float acc = H[k] * xb[0];
                    for (int j = 1; j <= k; j++) acc = fmaf(H[k-j], xb[j], acc);
                    yb[k] = fmaf(C1[k], z1, acc);
                }
                for (int k = 4; k < 8; k++) {
                    float A = H[k] * xb[0];
                    A = fmaf(H[k-1], xb[1], A); A = fmaf(H[k-2], xb[2], A); A = fmaf(H[k-3], xb[3], A);
                    A = fmaf(C1[k], z1, A);
                    float B = H[k-4] * xb[4];
                    if (k >= 5) B = fmaf(H[k-5], xb[5], B);
                    if (k >= 6) B = fmaf(H[k-6], xb[6], B);
                    if (k >= 7) B = fmaf(H[k-7], xb[7], B);
                    yb[k] = A + B;
                }
                z1 = fmaf(-a1, yb[7], b0 * xb[7]);
            }
        }
        // Check vDSP_vdiv + vDSP_vsq + vDSP_vmma / vDSP_vmsb / vDSP_vma / etc.
        // Note: vDSP_vdiv(B, 1, A, 1, C, 1, N) computes C = A / B!
        for (int m = 0; m < 10; m++) {
            for (int pos = 0; pos < N; pos += 512) {
                float *f = gf + pos, *s = gs + pos, *o = out + pos;
                if (m == 0) {
                    // vDSP_vdiv + vDSP_vsq + (1-r2)*f + r2*s via vDSP_vmma
                    vDSP_vdiv(s, 1, f, 1, r, 1, 512);
                    vDSP_vsq(r, 1, r2, 1, 512);
                    float neg1 = -1.0f, one = 1.0f;
                    vDSP_vsmsa(r2, 1, &neg1, &one, om, 1, 512);
                    vDSP_vmma(om, 1, f, 1, r2, 1, s, 1, o, 1, 512);
                } else if (m == 1) {
                    // vDSP_vdiv + vDSP_vsq + scalar (1-r2)*f + r2*s
                    vDSP_vdiv(s, 1, f, 1, r, 1, 512);
                    vDSP_vsq(r, 1, r2, 1, 512);
                    for (int i = 0; i < 512; i++) o[i] = (1.0f - r2[i]) * f[i] + r2[i] * s[i];
                } else if (m == 2) {
                    // vDSP_vdiv + vDSP_vsq + vDSP_vsub + vDSP_vma: f + r2*(s-f)
                    vDSP_vdiv(s, 1, f, 1, r, 1, 512);
                    vDSP_vsq(r, 1, r2, 1, 512);
                    vDSP_vsub(f, 1, s, 1, om, 1, 512); // om = s - f
                    vDSP_vma(r2, 1, om, 1, f, 1, o, 1, 512);
                } else if (m == 3) {
                    // vDSP_vclip r to [0, 1] first? Here f < s so r in (0, 1). Try: f + r2*s - r2*f
                    for (int i = 0; i < 512; i++) {
                        float ri = f[i] / s[i]; float ri2 = ri * ri;
                        o[i] = (f[i] + ri2 * s[i]) - ri2 * f[i];
                    }
                } else if (m == 4) {
                    // f + (r2 * s - r2 * f)
                    for (int i = 0; i < 512; i++) {
                        float ri = f[i] / s[i]; float ri2 = ri * ri;
                        o[i] = f[i] + (ri2 * s[i] - ri2 * f[i]);
                    }
                } else if (m == 5) {
                    // vDSP_vintb? No, check NEON vrecpe + 1 step or 2 steps!
                    for (int i = 0; i < 512; i += 4) {
                        float32x4_t vf = vld1q_f32(f + i);
                        float32x4_t vs = vld1q_f32(s + i);
                        float32x4_t inv = vrecpeq_f32(vs);
                        inv = vmulq_f32(inv, vrecpsq_f32(vs, inv));
                        inv = vmulq_f32(inv, vrecpsq_f32(vs, inv));
                        float32x4_t vr = vmulq_f32(vf, inv);
                        float32x4_t vr2 = vmulq_f32(vr, vr);
                        float32x4_t v1 = vdupq_n_f32(1.0f);
                        float32x4_t vo = vaddq_f32(vmulq_f32(vsubq_f32(v1, vr2), vf), vmulq_f32(vr2, vs));
                        vst1q_f32(o + i, vo);
                    }
                } else if (m == 6) {
                    // NEON vrecpe + 1 step (fast reciprocal!)
                    for (int i = 0; i < 512; i += 4) {
                        float32x4_t vf = vld1q_f32(f + i);
                        float32x4_t vs = vld1q_f32(s + i);
                        float32x4_t inv = vrecpeq_f32(vs);
                        inv = vmulq_f32(inv, vrecpsq_f32(vs, inv));
                        float32x4_t vr = vmulq_f32(vf, inv);
                        float32x4_t vr2 = vmulq_f32(vr, vr);
                        float32x4_t v1 = vdupq_n_f32(1.0f);
                        float32x4_t vo = vaddq_f32(vmulq_f32(vsubq_f32(v1, vr2), vf), vmulq_f32(vr2, vs));
                        vst1q_f32(o + i, vo);
                    }
                } else if (m == 7) {
                    // Wait: what about g = (f*f)/s + (1 - (f/s)^2)*f? Or g = f + f*f/s - f*f*f/(s*s)?
                    for (int i = 0; i < 512; i++) {
                        float a = f[i] / s[i];
                        float a2 = a * a;
                        o[i] = f[i] + a2 * s[i] - a2 * f[i]; // same as (f+a2*s)-a2*f
                        // try: f - a2*f + a2*s
                        o[i] = (f[i] - a2 * f[i]) + a2 * s[i];
                    }
                } else if (m == 8) {
                    // vDSP_vdiv + vDSP_vsq + scalar fmaf(1-r2, f, r2*s)
                    vDSP_vdiv(s, 1, f, 1, r, 1, 512);
                    vDSP_vsq(r, 1, r2, 1, 512);
                    for (int i = 0; i < 512; i++) o[i] = fmaf(1.0f - r2[i], f[i], r2[i] * s[i]);
                } else {
                    // vDSP_vdiv + vDSP_vsq + vDSP_vintb (interpolate)? No: vDSP_vmul + vDSP_vma
                    // Wait: what about (s * r2) + (f * (1 - r2)) with 1/s = 1.0f / s
                    // Try: w = 1 - (1 - f/s)?? No: w = (f/s)*(f/s); wait: what if w = f / s then w = w * w in vDSP_vmul?
                    for (int i = 0; i < 512; i++) {
                        float ri = f[i] / s[i]; float ri2 = ri * ri;
                        // fmaf(s - f, ri2, f) vs (1 - ri2) * f + ri2 * s with exact f32!
                        // Try: f * (1 - ri2) + s * ri2? Same as m=1 without vDSP_vdiv.
                        // Try: s * ri2 + (f - f * ri2)
                        o[i] = fmaf(s[i], ri2, fmaf(-f[i], ri2, f[i]));
                    }
                }
            }
            int diffs = 0, mx = 0;
            for (int i = 2048; i < N; i++) {
                int d = (int)(f2u(out[i]) - f2u(g_ref[i]));
                if (d != 0) { diffs++; int ad = d < 0 ? -d : d; if (ad > mx) mx = ad; }
            }
            if (diffs < 200) {
                printf("du=%+d m=%d: diffs=%4d/%d max_ulp=%d\n", du, m, diffs, N-2048, mx);
            }
        }
    }
    free(g_in); free(gf); free(gs); free(r); free(r2); free(om); free(out);
}
