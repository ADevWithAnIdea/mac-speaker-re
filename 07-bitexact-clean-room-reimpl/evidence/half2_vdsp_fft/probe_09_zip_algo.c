#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// Test M=4: exact radix-4 butterfly!
static void test_zip_4(void) {
    FFTSetup setup = vDSP_create_fftsetup(2, kFFTRadix2);
    uint32_t rng = 0x11112222u;
    int df = 0, di = 0;
    for (int t = 0; t < 1000; t++) {
        float in_r[4], in_i[4], ref_r[4], ref_i[4], out_r[4], out_i[4];
        for (int i = 0; i < 4; i++) {
            rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        // FWD
        memcpy(ref_r, in_r, 16); memcpy(ref_i, in_i, 16);
        DSPSplitComplex ref = {ref_r, ref_i};
        vDSP_fft_zip(setup, &ref, 1, 2, kFFTDirection_Forward);

        float a0r = in_r[0] + in_r[2], a0i = in_i[0] + in_i[2];
        float a1r = in_r[0] - in_r[2], a1i = in_i[0] - in_i[2];
        float b0r = in_r[1] + in_r[3], b0i = in_i[1] + in_i[3];
        float b1r = in_r[1] - in_r[3], b1i = in_i[1] - in_i[3];
        out_r[0] = a0r + b0r; out_i[0] = a0i + b0i;
        out_r[2] = a0r - b0r; out_i[2] = a0i - b0i;
        out_r[1] = a1r + b1i; out_i[1] = a1i - b1r;
        out_r[3] = a1r - b1i; out_i[3] = a1i + b1r;
        for (int i = 0; i < 4; i++) {
            if (f2u(ref_r[i]) != f2u(out_r[i])) df++;
            if (f2u(ref_i[i]) != f2u(out_i[i])) df++;
        }

        // INV
        memcpy(ref_r, in_r, 16); memcpy(ref_i, in_i, 16);
        vDSP_fft_zip(setup, &ref, 1, 2, kFFTDirection_Inverse);
        out_r[0] = a0r + b0r; out_i[0] = a0i + b0i;
        out_r[2] = a0r - b0r; out_i[2] = a0i - b0i;
        out_r[1] = a1r - b1i; out_i[1] = a1i + b1r;
        out_r[3] = a1r + b1i; out_i[3] = a1i - b1r;
        for (int i = 0; i < 4; i++) {
            if (f2u(ref_r[i]) != f2u(out_r[i])) di++;
            if (f2u(ref_i[i]) != f2u(out_i[i])) di++;
        }
    }
    printf("M=4 (1000 trials): FWD_diffs=%d INV_diffs=%d\n", df, di);
    vDSP_destroy_fftsetup(setup);
}

// Probe M=8: DIT vs DIF, FMA vs non-FMA, exact constant for sqrt(2)/2!
static void test_zip_8(void) {
    FFTSetup setup = vDSP_create_fftsetup(3, kFFTRadix2);
    // First dump impulses x[k]=1 for k=0..7 (real part)
    printf("\n=== M=8 impulses ===\n");
    for (int k = 0; k < 8; k++) {
        float r[8] = {0}, im[8] = {0};
        r[k] = 1.0f;
        DSPSplitComplex c = {r, im};
        vDSP_fft_zip(setup, &c, 1, 3, kFFTDirection_Forward);
        printf("r[%d]=1: [1]=(%08x,%08x) [3]=(%08x,%08x)\n", k,
               f2u(r[1]), f2u(im[1]), f2u(r[3]), f2u(im[3]));
    }

    // DIT vs DIF test on M=8:
    // Put r[1] = 2.0f, im[3] = -2.0f, r[5] = 0x1p-24f (and check Z[1])
    // In DIT: even=(0,2,4,6)=0, odd=(1,3,5,7):
    //   b0 = x[1]+x[5] = 2+eps, b1 = x[1]-x[5] = 2-eps, b2 = x[3]+x[7] = -2i, b3 = x[3]-x[7] = -2i
    //   odd_fft[1] = b1 - i*b3 = (2-eps) - i*(-2i) = (2-eps) - 2 = -eps!
    //   Then Z[1] = 0 + W_8^1 * (-eps) = (-eps*c, +eps*s) != 0!
    // Wait: what if we put r[1] = 2.0f, im[3] = -2.0f, r[7] = 0, im[1] = 0, and r[0] = 0x1p-24f?
    //   In DIT: odd_fft[1] = 2 - 2 = 0 BEFORE W_8^1, so Z[1] = r[0] = (eps, 0)!
    //   In DIF: stage 1 gives d1 = (2, 0)*W_8^1 = (2c, -2s), d3 = (0, -2)*W_8^3 = (0, -2)*(-c, -s) = (-2s, +2c)!
    //   Wait: d1 = (2c, -2s), d3 = (-2s, +2c), then stage 2 does d1 - i*d3 = (2c, -2s) - i*(-2s, +2c) = (2c+2c, ...)? No, check sign!
    // Let's just test BOTH DIT and DIF directly on 1000 random trials!
    float s2 = 0.70710676908493041992f; // 0x3f3504f3
    // Wait: also check if c = 0x3f3504f3, s = 0x3f3504f4 or both 0x3f3504f3!
    uint32_t rng = 0x33334444u;
    int d_dit_nf = 0, d_dit_f1 = 0, d_dit_s2 = 0, d_dif_nf = 0, d_dif_s2 = 0;
    for (int t = 0; t < 1000; t++) {
        float in_r[8], in_i[8], ref_r[8], ref_i[8];
        for (int i = 0; i < 8; i++) {
            rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        memcpy(ref_r, in_r, 32); memcpy(ref_i, in_i, 32);
        DSPSplitComplex ref = {ref_r, ref_i};
        vDSP_fft_zip(setup, &ref, 1, 3, kFFTDirection_Forward);

        // DIT: two 4-pt FFTs (evens 0,2,4,6 and odds 1,3,5,7), then radix-2 combine with W_8^k
        float er[4], ei[4], or_[4], oi[4];
        {
            float a0r = in_r[0]+in_r[4], a0i = in_i[0]+in_i[4];
            float a1r = in_r[0]-in_r[4], a1i = in_i[0]-in_i[4];
            float b0r = in_r[2]+in_r[6], b0i = in_i[2]+in_i[6];
            float b1r = in_r[2]-in_r[6], b1i = in_i[2]-in_i[6];
            er[0]=a0r+b0r; ei[0]=a0i+b0i; er[2]=a0r-b0r; ei[2]=a0i-b0i;
            er[1]=a1r+b1i; ei[1]=a1i-b1r; er[3]=a1r-b1i; ei[3]=a1i+b1r;
        }
        {
            float a0r = in_r[1]+in_r[5], a0i = in_i[1]+in_i[5];
            float a1r = in_r[1]-in_r[5], a1i = in_i[1]-in_i[5];
            float b0r = in_r[3]+in_r[7], b0i = in_i[3]+in_i[7];
            float b1r = in_r[3]-in_r[7], b1i = in_i[3]-in_i[7];
            or_[0]=a0r+b0r; oi[0]=a0i+b0i; or_[2]=a0r-b0r; oi[2]=a0i-b0i;
            or_[1]=a1r+b1i; oi[1]=a1i-b1r; or_[3]=a1r-b1i; oi[3]=a1i+b1r;
        }
        for (int mode = 0; mode < 3; mode++) {
            float xr[8], xi[8];
            xr[0] = er[0] + or_[0]; xi[0] = ei[0] + oi[0];
            xr[4] = er[0] - or_[0]; xi[4] = ei[0] - oi[0];
            // k=2: W_8^2 = -i -> (-i)*(or2 + i*oi2) = oi2 - i*or2
            xr[2] = er[2] + oi[2]; xi[2] = ei[2] - or_[2];
            xr[6] = er[2] - oi[2]; xi[6] = ei[2] + or_[2];
            // k=1: W_8^1 = (s2, -s2), k=3: W_8^3 = (-s2, -s2)
            float t1r, t1i, t3r, t3i;
            if (mode == 0) { // non-fma: c*r + s*i, c*i - s*r
                t1r = s2*or_[1] + s2*oi[1]; t1i = s2*oi[1] - s2*or_[1];
                t3r = -s2*or_[3] + s2*oi[3]; t3i = -s2*oi[3] - s2*or_[3];
            } else if (mode == 1) { // fma
                t1r = fmaf(s2, or_[1], s2*oi[1]); t1i = fmaf(s2, oi[1], -(s2*or_[1]));
                t3r = fmaf(-s2, or_[3], s2*oi[3]); t3i = fmaf(-s2, oi[3], -(s2*or_[3]));
            } else { // factored s2*(r+i)
                t1r = s2*(or_[1] + oi[1]); t1i = s2*(oi[1] - or_[1]);
                t3r = s2*(oi[3] - or_[3]); t3i = -s2*(or_[3] + oi[3]);
            }
            xr[1] = er[1] + t1r; xi[1] = ei[1] + t1i;
            xr[5] = er[1] - t1r; xi[5] = ei[1] - t1i;
            xr[3] = er[3] + t3r; xi[3] = ei[3] + t3i;
            xr[7] = er[3] - t3r; xi[7] = ei[3] - t3i;
            int *cnt = (mode==0)?&d_dit_nf:(mode==1)?&d_dit_f1:&d_dit_s2;
            for (int i = 0; i < 8; i++) {
                if (f2u(xr[i]) != f2u(ref_r[i])) (*cnt)++;
                if (f2u(xi[i]) != f2u(ref_i[i])) (*cnt)++;
            }
        }

        // DIF: radix-2 stage 1 (0,4),(1,5),(2,6),(3,7), then two 4-pt FFTs
        for (int mode = 0; mode < 2; mode++) {
            float pr[4], pi[4], qr[4], qi[4];
            for (int k = 0; k < 4; k++) {
                pr[k] = in_r[k] + in_r[k+4]; pi[k] = in_i[k] + in_i[k+4];
                qr[k] = in_r[k] - in_r[k+4]; qi[k] = in_i[k] - in_i[k+4];
            }
            // Multiply qr[1..3] by W_8^k
            float t1r, t1i, t3r, t3i;
            if (mode == 0) {
                t1r = s2*qr[1] + s2*qi[1]; t1i = s2*qi[1] - s2*qr[1];
                t3r = -s2*qr[3] + s2*qi[3]; t3i = -s2*qi[3] - s2*qr[3];
            } else {
                t1r = s2*(qr[1] + qi[1]); t1i = s2*(qi[1] - qr[1]);
                t3r = s2*(qi[3] - qr[3]); t3i = -s2*(qr[3] + qi[3]);
            }
            qr[1] = t1r; qi[1] = t1i;
            float t2r = qi[2], t2i = -qr[2]; qr[2] = t2r; qi[2] = t2i;
            qr[3] = t3r; qi[3] = t3i;

            float xr[8], xi[8];
            // 4-pt FFT on p -> even outputs 0, 2, 4, 6
            {
                float a0r = pr[0]+pr[2], a0i = pi[0]+pi[2];
                float a1r = pr[0]-pr[2], a1i = pi[0]-pi[2];
                float b0r = pr[1]+pr[3], b0i = pi[1]+pi[3];
                float b1r = pr[1]-pr[3], b1i = pi[1]-pi[3];
                xr[0]=a0r+b0r; xi[0]=a0i+b0i; xr[4]=a0r-b0r; xi[4]=a0i-b0i;
                xr[2]=a1r+b1i; xi[2]=a1i-b1r; xr[6]=a1r-b1i; xi[6]=a1i+b1r;
            }
            // 4-pt FFT on q -> odd outputs 1, 3, 5, 7
            {
                float a0r = qr[0]+qr[2], a0i = qi[0]+qi[2];
                float a1r = qr[0]-qr[2], a1i = qi[0]-qi[2];
                float b0r = qr[1]+qr[3], b0i = qi[1]+qi[3];
                float b1r = qr[1]-qr[3], b1i = qi[1]-qi[3];
                xr[1]=a0r+b0r; xi[1]=a0i+b0i; xr[5]=a0r-b0r; xi[5]=a0i-b0i;
                xr[3]=a1r+b1i; xi[3]=a1i-b1r; xr[7]=a1r-b1i; xi[7]=a1i+b1r;
            }
            int *cnt = (mode==0)?&d_dif_nf:&d_dif_s2;
            for (int i = 0; i < 8; i++) {
                if (f2u(xr[i]) != f2u(ref_r[i])) (*cnt)++;
                if (f2u(xi[i]) != f2u(ref_i[i])) (*cnt)++;
            }
        }
    }
    printf("M=8 FWD (1000 trials): DIT_nf=%d DIT_fma=%d DIT_s2=%d | DIF_nf=%d DIF_s2=%d\n",
           d_dit_nf, d_dit_f1, d_dit_s2, d_dif_nf, d_dif_s2);
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    test_zip_4();
    test_zip_8();
    return 0;
}
