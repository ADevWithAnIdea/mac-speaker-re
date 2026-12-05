#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void fft4_fwd(const float *ir, const float *ii, int stride, float *or_, float *oi) {
    float a0r = ir[0] + ir[2*stride], a0i = ii[0] + ii[2*stride];
    float a1r = ir[0] - ir[2*stride], a1i = ii[0] - ii[2*stride];
    float b0r = ir[stride] + ir[3*stride], b0i = ii[stride] + ii[3*stride];
    float b1r = ir[stride] - ir[3*stride], b1i = ii[stride] - ii[3*stride];
    or_[0] = a0r + b0r; oi[0] = a0i + b0i;
    or_[2] = a0r - b0r; oi[2] = a0i - b0i;
    or_[1] = a1r + b1i; oi[1] = a1i - b1r;
    or_[3] = a1r - b1i; oi[3] = a1i + b1r;
}

static void fft8_fwd(const float *ir, const float *ii, int stride, float *xr, float *xi) {
    float er[4], ei[4], or_[4], oi[4];
    fft4_fwd(ir, ii, stride * 2, er, ei);
    fft4_fwd(ir + stride, ii + stride, stride * 2, or_, oi);
    const float s2 = 0.70710676908493041992f;
    xr[0] = er[0] + or_[0]; xi[0] = ei[0] + oi[0];
    xr[4] = er[0] - or_[0]; xi[4] = ei[0] - oi[0];
    xr[2] = er[2] + oi[2];  xi[2] = ei[2] - or_[2];
    xr[6] = er[2] - oi[2];  xi[6] = ei[2] + or_[2];
    float t1r = s2 * (or_[1] + oi[1]), t1i = s2 * (oi[1] - or_[1]);
    xr[1] = er[1] + t1r; xi[1] = ei[1] + t1i;
    xr[5] = er[1] - t1r; xi[5] = ei[1] - t1i;
    float t3r = s2 * (oi[3] - or_[3]), t3i = -s2 * (or_[3] + oi[3]);
    xr[3] = er[3] + t3r; xi[3] = ei[3] + t3i;
    xr[7] = er[3] - t3r; xi[7] = ei[3] - t3i;
}

static void test_zip_16(void) {
    FFTSetup setup = vDSP_create_fftsetup(4, kFFTRadix2);
    // Dump impulses r[1]=1 for M=16 -> gives W_16^k for k=0..15!
    float r1[16] = {0}, i1[16] = {0};
    r1[1] = 1.0f;
    DSPSplitComplex c1 = {r1, i1};
    vDSP_fft_zip(setup, &c1, 1, 4, kFFTDirection_Forward);
    printf("=== M=16 impulse r[1]=1 (W_16^k) ===\n");
    for (int k = 0; k < 8; k++) {
        float c_sf = cosf((float)k * (float)(2.0 * M_PI / 16));
        float s_sf = -sinf((float)k * (float)(2.0 * M_PI / 16));
        printf("  k=%d: act=(%08x,%08x) cosf/sinf=(%08x,%08x)\n", k,
               f2u(r1[k]), f2u(i1[k]), f2u(c_sf), f2u(s_sf));
    }

    // Use exact twiddles W_16^k = (r1[k], i1[k]) -> c = r1[k], s = -i1[k]
    float tw_c[16], tw_s[16];
    for (int k = 0; k < 16; k++) { tw_c[k] = r1[k]; tw_s[k] = -i1[k]; }

    // Test 3 algorithms x {non-FMA, FMA1, FMA2}:
    // 1. DIT Radix-2 (two 8-pt FFTs + radix-2 stage)
    // 2. DIT Radix-4 (four 4-pt FFTs + radix-4 stage)
    // 3. DIT Split-Radix (one 8-pt even + two 4-pt odd + split-radix L-butterfly)
    int d_r2[3] = {0}, d_r4[3] = {0}, d_sr[3] = {0};
    int d_r2_s2 = 0, d_r4_s2 = 0, d_sr_s2 = 0;
    uint32_t rng = 0x55556666u;

    for (int t = 0; t < 500; t++) {
        float in_r[16], in_i[16], ref_r[16], ref_i[16];
        for (int i = 0; i < 16; i++) {
            rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        memcpy(ref_r, in_r, 64); memcpy(ref_i, in_i, 64);
        DSPSplitComplex ref = {ref_r, ref_i};
        vDSP_fft_zip(setup, &ref, 1, 4, kFFTDirection_Forward);

        // 1. DIT Radix-2:
        float er[8], ei[8], or_[8], oi[8];
        fft8_fwd(in_r, in_i, 2, er, ei);
        fft8_fwd(in_r + 1, in_i + 1, 2, or_, oi);
        for (int fm = 0; fm < 3; fm++) {
            float xr[16], xi[16];
            for (int k = 0; k < 8; k++) {
                float tr, ti;
                if (k == 0) { tr = or_[0]; ti = oi[0]; }
                else if (k == 4) { tr = oi[4]; ti = -or_[4]; }
                else {
                    float c = tw_c[k], s = tw_s[k];
                    if (fm == 0) { tr = c*or_[k] + s*oi[k]; ti = c*oi[k] - s*or_[k]; }
                    else if (fm == 1) { tr = fmaf(c, or_[k], s*oi[k]); ti = fmaf(c, oi[k], -(s*or_[k])); }
                    else { tr = fmaf(s, oi[k], c*or_[k]); ti = fmaf(-s, or_[k], c*oi[k]); }
                }
                xr[k] = er[k] + tr; xi[k] = ei[k] + ti;
                xr[k+8] = er[k] - tr; xi[k+8] = ei[k] - ti;
            }
            for (int i = 0; i < 16; i++) {
                if (f2u(xr[i]) != f2u(ref_r[i])) d_r2[fm]++;
                if (f2u(xi[i]) != f2u(ref_i[i])) d_r2[fm]++;
            }
        }

        // 2. DIT Radix-4: four 4-pt FFTs (0,4,8,12), (1,5,9,13), (2,6,10,14), (3,7,11,15)
        float f0r[4], f0i[4], f1r[4], f1i[4], f2r[4], f2i[4], f3r[4], f3i[4];
        fft4_fwd(in_r + 0, in_i + 0, 4, f0r, f0i);
        fft4_fwd(in_r + 1, in_i + 1, 4, f1r, f1i);
        fft4_fwd(in_r + 2, in_i + 2, 4, f2r, f2i);
        fft4_fwd(in_r + 3, in_i + 3, 4, f3r, f3i);
        for (int fm = 0; fm < 3; fm++) {
            float xr[16], xi[16];
            for (int k = 0; k < 4; k++) {
                float a0r = f0r[k], a0i = f0i[k];
                float a1r, a1i, a2r, a2i, a3r, a3i;
                if (k == 0) {
                    a1r = f1r[0]; a1i = f1i[0];
                    a2r = f2r[0]; a2i = f2i[0];
                    a3r = f3r[0]; a3i = f3i[0];
                } else {
                    float c1 = tw_c[k], s1 = tw_s[k];
                    float c2 = tw_c[2*k], s2 = tw_s[2*k];
                    float c3 = tw_c[3*k], s3 = tw_s[3*k];
                    if (fm == 0) {
                        a1r = c1*f1r[k] + s1*f1i[k]; a1i = c1*f1i[k] - s1*f1r[k];
                        a2r = c2*f2r[k] + s2*f2i[k]; a2i = c2*f2i[k] - s2*f2r[k];
                        a3r = c3*f3r[k] + s3*f3i[k]; a3i = c3*f3i[k] - s3*f3r[k];
                    } else if (fm == 1) {
                        a1r = fmaf(c1, f1r[k], s1*f1i[k]); a1i = fmaf(c1, f1i[k], -(s1*f1r[k]));
                        a2r = fmaf(c2, f2r[k], s2*f2i[k]); a2i = fmaf(c2, f2i[k], -(s2*f2r[k]));
                        a3r = fmaf(c3, f3r[k], s3*f3i[k]); a3i = fmaf(c3, f3i[k], -(s3*f3r[k]));
                    } else {
                        a1r = fmaf(s1, f1i[k], c1*f1r[k]); a1i = fmaf(-s1, f1r[k], c1*f1i[k]);
                        a2r = fmaf(s2, f2i[k], c2*f2r[k]); a2i = fmaf(-s2, f2r[k], c2*f2i[k]);
                        a3r = fmaf(s3, f3i[k], c3*f3r[k]); a3i = fmaf(-s3, f3r[k], c3*f3i[k]);
                    }
                }
                float t0r = a0r + a2r, t0i = a0i + a2i;
                float t1r = a0r - a2r, t1i = a0i - a2i;
                float t2r = a1r + a3r, t2i = a1i + a3i;
                float t3r = a1r - a3r, t3i = a1i - a3i;
                xr[k]    = t0r + t2r; xi[k]    = t0i + t2i;
                xr[k+8]  = t0r - t2r; xi[k+8]  = t0i - t2i;
                xr[k+4]  = t1r + t3i; xi[k+4]  = t1i - t3r;
                xr[k+12] = t1r - t3i; xi[k+12] = t1i + t3r;
            }
            for (int i = 0; i < 16; i++) {
                if (f2u(xr[i]) != f2u(ref_r[i])) d_r4[fm]++;
                if (f2u(xi[i]) != f2u(ref_i[i])) d_r4[fm]++;
            }
        }

        // 3. DIT Split-Radix: er[8] (evens), f1[4] (4n+1), f3[4] (4n+3)
        for (int fm = 0; fm < 3; fm++) {
            float xr[16], xi[16];
            for (int k = 0; k < 4; k++) {
                float u1r, u1i, u3r, u3i;
                if (k == 0) {
                    u1r = f1r[0]; u1i = f1i[0];
                    u3r = f3r[0]; u3i = f3i[0];
                } else {
                    float c1 = tw_c[k], s1 = tw_s[k];
                    float c3 = tw_c[3*k], s3 = tw_s[3*k];
                    if (fm == 0) {
                        u1r = c1*f1r[k] + s1*f1i[k]; u1i = c1*f1i[k] - s1*f1r[k];
                        u3r = c3*f3r[k] + s3*f3i[k]; u3i = c3*f3i[k] - s3*f3r[k];
                    } else if (fm == 1) {
                        u1r = fmaf(c1, f1r[k], s1*f1i[k]); u1i = fmaf(c1, f1i[k], -(s1*f1r[k]));
                        u3r = fmaf(c3, f3r[k], s3*f3i[k]); u3i = fmaf(c3, f3i[k], -(s3*f3r[k]));
                    } else {
                        u1r = fmaf(s1, f1i[k], c1*f1r[k]); u1i = fmaf(-s1, f1r[k], c1*f1i[k]);
                        u3r = fmaf(s3, f3i[k], c3*f3r[k]); u3i = fmaf(-s3, f3r[k], c3*f3i[k]);
                    }
                }
                float sumr = u1r + u3r, sumi = u1i + u3i;
                float difr = u1r - u3r, difi = u1i - u3i;
                xr[k]    = er[k]   + sumr; xi[k]    = ei[k]   + sumi;
                xr[k+8]  = er[k]   - sumr; xi[k+8]  = ei[k]   - sumi;
                xr[k+4]  = er[k+4] + difi; xi[k+4]  = ei[k+4] - difr;
                xr[k+12] = er[k+4] - difi; xi[k+12] = ei[k+4] + difr;
            }
            for (int i = 0; i < 16; i++) {
                if (f2u(xr[i]) != f2u(ref_r[i])) d_sr[fm]++;
                if (f2u(xi[i]) != f2u(ref_i[i])) d_sr[fm]++;
            }
        }
        (void)d_r2_s2; (void)d_r4_s2; (void)d_sr_s2;
    }

    printf("M=16 FWD (500 trials):\n");
    printf("  DIT Radix-2:     nf=%d fma1=%d fma2=%d\n", d_r2[0], d_r2[1], d_r2[2]);
    printf("  DIT Radix-4:     nf=%d fma1=%d fma2=%d\n", d_r4[0], d_r4[1], d_r4[2]);
    printf("  DIT Split-Radix: nf=%d fma1=%d fma2=%d\n", d_sr[0], d_sr[1], d_sr[2]);
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    test_zip_16();
    return 0;
}
