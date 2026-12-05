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

static void probe_r4_dit_vs_dif(void) {
    FFTSetup setup = vDSP_create_fftsetup(4, kFFTRadix2);

    // First dump ALL 16 bins of r[1]=1, r[2]=1, r[3]=1!
    for (int src = 1; src <= 3; src++) {
        float r[16] = {0}, im[16] = {0};
        r[src] = 1.0f;
        DSPSplitComplex c = {r, im};
        vDSP_fft_zip(setup, &c, 1, 4, kFFTDirection_Forward);
        printf("r[%d]=1:\n", src);
        for (int k = 0; k < 16; k++) {
            printf("  [%2d]=(%08x,%08x)", k, f2u(r[k]), f2u(im[k]));
            if ((k & 3) == 3) printf("\n");
        }
    }

    // Build exact twiddle matrix W[j][n] from r[n]=1 at bin j (for DIT) or from (float)cos/sin
    // Wait: check if (float)cos(2*M_PI*k/16) matches r[1]=1 at all bins!
    printf("\nCheck (float)cos/sin(2*M_PI*m/16) for m=0..15:\n");
    for (int m = 0; m < 16; m++) {
        float c = (float)cos(2.0 * M_PI * m / 16.0);
        float s = (float)(-sin(2.0 * M_PI * m / 16.0));
        printf("  m=%2d: (%08x, %08x)\n", m, f2u(c), f2u(s));
    }

    // Check bin-by-bin diffs on 200 trials for:
    // A: DIT Radix-4 (k=0..3, inner=4-pt on stride 4, twiddles on f1,f2,f3)
    // B: DIF Radix-4 (n=0..3, outer=4-pt on stride 4, twiddles on outputs 1,2,3, then 4-pt on contiguous 4!)
    // Also check FMA vs non-FMA, and ALSO check twiddle order (c*r + s*i vs fma)!
    // Wait: in DIT-R4, what if the 4-pt butterfly does (a0+a2) + (a1+a3) vs ((a0+a1)+(a2+a3))?
    // We ALREADY checked Z[4] cancellation tree:
    //   pair(0, 8): 6/6, pair(0, 4): 4/6, pair(0, 2): 0/6!
    //   Wait: (0,8) FIRST, then (4,12), then (2,10)&(6,14)!!
    //   In BOTH DIT-R4 and DIF-R4:
    //     Stage 1 combines (0,8) & (4,12) -> 4-pt on (0,4,8,12)!
    //     Stage 2 combines (0,2) & (1,3) -> 4-pt on (0,1,2,3)!
    //   Wait: in Z[4], pair(0,2) had 0/6 even survivors -> meaning 0 and 2 are NOT combined before 4,6,8,10,12,14!
    //   Check: in 4-pt(0,4,8,12) = a0, 4-pt(2,6,10,14) = a2:
    //     Z[4] = (a0[0] - a2[0])? No, Z[4] = f0[0] - i*f1[0] - f2[0] + i*f3[0]!
    //     Wait: f0[0] = (0+8)+(4+12), f2[0] = (2+10)+(6+14)!
    //     So if r[0]=2, r[2]=+2 (which cancel in Z[4] since W_16^(4*2)=-1), then r[0] is added to r[8], r[4], r[12] BEFORE subtracting f2[0]!
    //     So 4,8,12,6,10,14 ALL get absorbed by r[0]=2 or r[2]=2 -> 0/6 survivors! MATCHES BOTH DIT-R4 AND DIF-R4!

    int bin_dit[3][16] = {{0}}, bin_dif[3][16] = {{0}};
    uint32_t rng = 0xCAFEBABEu;
    for (int t = 0; t < 200; t++) {
        float in_r[16], in_i[16], ref_r[16], ref_i[16];
        for (int i = 0; i < 16; i++) {
            rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        memcpy(ref_r, in_r, 64); memcpy(ref_i, in_i, 64);
        DSPSplitComplex ref = {ref_r, ref_i};
        vDSP_fft_zip(setup, &ref, 1, 4, kFFTDirection_Forward);

        // DIT-R4 (using double-precision cast twiddles)
        float f0r[4], f0i[4], f1r[4], f1i[4], f2r[4], f2i[4], f3r[4], f3i[4];
        fft4_fwd(in_r+0, in_i+0, 4, f0r, f0i);
        fft4_fwd(in_r+1, in_i+1, 4, f1r, f1i);
        fft4_fwd(in_r+2, in_i+2, 4, f2r, f2i);
        fft4_fwd(in_r+3, in_i+3, 4, f3r, f3i);
        for (int fm = 0; fm < 3; fm++) {
            float xr[16], xi[16];
            for (int k = 0; k < 4; k++) {
                float a0r = f0r[k], a0i = f0i[k];
                float c1 = (float)cos(2*M_PI*k/16),   s1 = (float)sin(2*M_PI*k/16);
                float c2 = (float)cos(2*M_PI*2*k/16), s2 = (float)sin(2*M_PI*2*k/16);
                float c3 = (float)cos(2*M_PI*3*k/16), s3 = (float)sin(2*M_PI*3*k/16);
                float a1r, a1i, a2r, a2i, a3r, a3i;
                if (fm == 0) {
                    a1r = c1*f1r[k]+s1*f1i[k]; a1i = c1*f1i[k]-s1*f1r[k];
                    a2r = c2*f2r[k]+s2*f2i[k]; a2i = c2*f2i[k]-s2*f2r[k];
                    a3r = c3*f3r[k]+s3*f3i[k]; a3i = c3*f3i[k]-s3*f3r[k];
                } else if (fm == 1) {
                    a1r = fmaf(c1,f1r[k],s1*f1i[k]); a1i = fmaf(c1,f1i[k],-(s1*f1r[k]));
                    a2r = fmaf(c2,f2r[k],s2*f2i[k]); a2i = fmaf(c2,f2i[k],-(s2*f2r[k]));
                    a3r = fmaf(c3,f3r[k],s3*f3i[k]); a3i = fmaf(c3,f3i[k],-(s3*f3r[k]));
                } else {
                    a1r = fmaf(s1,f1i[k],c1*f1r[k]); a1i = fmaf(-s1,f1r[k],c1*f1i[k]);
                    a2r = fmaf(s2,f2i[k],c2*f2r[k]); a2i = fmaf(-s2,f2r[k],c2*f2i[k]);
                    a3r = fmaf(s3,f3i[k],c3*f3r[k]); a3i = fmaf(-s3,f3r[k],c3*f3i[k]);
                }
                float t0r = a0r+a2r, t0i = a0i+a2i, t1r = a0r-a2r, t1i = a0i-a2i;
                float t2r = a1r+a3r, t2i = a1i+a3i, t3r = a1r-a3r, t3i = a1i-a3i;
                xr[k]=t0r+t2r; xi[k]=t0i+t2i; xr[k+8]=t0r-t2r; xi[k+8]=t0i-t2i;
                xr[k+4]=t1r+t3i; xi[k+4]=t1i-t3r; xr[k+12]=t1r-t3i; xi[k+12]=t1i+t3r;
            }
            for (int i = 0; i < 16; i++) {
                if (f2u(xr[i]) != f2u(ref_r[i]) || f2u(xi[i]) != f2u(ref_i[i])) bin_dit[fm][i]++;
            }
        }

        // DIF-R4:
        // Stage 1: for n=0..3, 4-pt on (n, n+4, n+8, n+12) -> produces (b0, b1, b2, b3)
        //   Multiply b_j by W_16^(j * n), store in g[j][n]
        // Stage 2: for j=0..3, 4-pt on g[j][0..3] -> outputs Z[4*k + j] (bit-reversed radix-4!)
        for (int fm = 0; fm < 3; fm++) {
            float gr[4][4], gi[4][4];
            for (int n = 0; n < 4; n++) {
                float br[4], bi[4];
                fft4_fwd(in_r + n, in_i + n, 4, br, bi);
                gr[0][n] = br[0]; gi[0][n] = bi[0];
                for (int j = 1; j < 4; j++) {
                    float c = (float)cos(2*M_PI*(j*n)/16), s = (float)sin(2*M_PI*(j*n)/16);
                    if (fm == 0) { gr[j][n] = c*br[j]+s*bi[j]; gi[j][n] = c*bi[j]-s*br[j]; }
                    else if (fm == 1) { gr[j][n] = fmaf(c,br[j],s*bi[j]); gi[j][n] = fmaf(c,bi[j],-(s*br[j])); }
                    else { gr[j][n] = fmaf(s,bi[j],c*br[j]); gi[j][n] = fmaf(-s,br[j],c*bi[j]); }
                }
            }
            float xr[16], xi[16];
            for (int j = 0; j < 4; j++) {
                float tr[4], ti[4];
                fft4_fwd(gr[j], gi[j], 1, tr, ti);
                for (int k = 0; k < 4; k++) {
                    xr[4*k + j] = tr[k];
                    xi[4*k + j] = ti[k];
                }
            }
            for (int i = 0; i < 16; i++) {
                if (f2u(xr[i]) != f2u(ref_r[i]) || f2u(xi[i]) != f2u(ref_i[i])) bin_dif[fm][i]++;
            }
        }
    }

    printf("\nPer-bin diffs over 200 trials (0 = EXACT!):\n");
    for (int fm = 0; fm < 3; fm++) {
        printf("DIT-R4 fm=%d:", fm);
        for (int i = 0; i < 16; i++) printf(" %3d", bin_dit[fm][i]);
        printf("\n");
    }
    for (int fm = 0; fm < 3; fm++) {
        printf("DIF-R4 fm=%d:", fm);
        for (int i = 0; i < 16; i++) printf(" %3d", bin_dif[fm][i]);
        printf("\n");
    }
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    probe_r4_dit_vs_dif();
    return 0;
}
