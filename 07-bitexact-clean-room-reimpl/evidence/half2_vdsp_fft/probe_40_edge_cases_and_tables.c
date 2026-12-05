#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static float *alloc64(size_t count) {
    void *p = NULL;
    size_t bytes = ((count * sizeof(float) + 63) / 64) * 64;
    if (posix_memalign(&p, 64, bytes) != 0) abort();
    memset(p, 0, bytes);
    return (float *)p;
}

static void extract_zrip_q1(int N, uint32_t *c_hex, uint32_t *s_hex) {
    int half = N / 2, q = N / 4, log2n = __builtin_ctz(N);
    FFTSetup setup = vDSP_create_fftsetup(log2n, kFFTRadix2);
    float *r = alloc64(half + 16), *im = alloc64(half + 16);
    im[0] = 1.0f;
    DSPSplitComplex sc = {r, im};
    vDSP_fft_zrip(setup, &sc, 1, log2n, kFFTDirection_Forward);
    c_hex[0] = f2u(1.0f); s_hex[0] = f2u(0.0f);
    for (int k = 1; k < q; k++) {
        c_hex[k] = f2u(r[k] * 0.5f);
        s_hex[k] = f2u(-im[k] * 0.5f);
    }
    c_hex[q] = f2u(-r[q] * 0.5f);
    s_hex[q] = f2u(-im[q] * 0.5f);
    free(r); free(im);
    vDSP_destroy_fftsetup(setup);
}

static void extract_dft_q1(int N, uint32_t *c_hex, uint32_t *s_hex) {
    int half = N / 2, q = N / 4;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    float *ir = alloc64(half + 16), *ii = alloc64(half + 16);
    float *or_ = alloc64(half + 16), *oi = alloc64(half + 16);
    ii[0] = 1.0f;
    vDSP_DFT_Execute(fwd, ir, ii, or_, oi);
    c_hex[0] = f2u(1.0f); s_hex[0] = f2u(0.0f);
    for (int k = 1; k < q; k++) {
        c_hex[k] = f2u(or_[k] * 0.5f);
        s_hex[k] = f2u(-oi[k] * 0.5f);
    }
    c_hex[q] = f2u(-or_[q] * 0.5f);
    s_hex[q] = f2u(-oi[q] * 0.5f);
    free(ir); free(ii); free(or_); free(oi);
    vDSP_DFT_DestroySetup(fwd);
}

int main(void) {
    uint32_t c1024[257], s1024[257];
    uint32_t c256[65], s256[65];
    uint32_t c640[161], s640[161];

    extract_dft_q1(1024, c1024, s1024);
    extract_zrip_q1(256, c256, s256);
    extract_dft_q1(640, c640, s640);

    // Check if c1024[4*k] == c256[k]!
    int d_1024_256 = 0;
    for (int k = 1; k <= 64; k++) {
        if (c1024[4*k] != c256[k] || s1024[4*k] != s256[k]) {
            d_1024_256++;
            printf("  diff 1024[4*%d] vs 256[%d]: 1024=(%08x,%08x) 256=(%08x,%08x)\n",
                   k, k, c1024[4*k], s1024[4*k], c256[k], s256[k]);
        }
    }
    printf("DFT(1024)[4k] vs zrip(256)[k] diffs: %d\n", d_1024_256);

    // Check ALL zrip(8, 16, 32, 64, 128) against zrip(256)[k * (256/N)]!
    int sizes[] = {8, 16, 32, 64, 128};
    for (int si = 0; si < 5; si++) {
        int N = sizes[si], q = N / 4, stride = 256 / N;
        uint32_t cn[65], sn[65];
        extract_zrip_q1(N, cn, sn);
        int d = 0;
        for (int k = 1; k <= q; k++) {
            if (cn[k] != c256[k * stride] || sn[k] != s256[k * stride]) {
                d++;
                printf("  diff zrip(%d)[%d] vs zrip(256)[%d]: (%08x,%08x) vs (%08x,%08x)\n",
                       N, k, k*stride, cn[k], sn[k], c256[k*stride], s256[k*stride]);
            }
        }
        printf("zrip(%3d) vs zrip(256) strided diffs: %d\n", N, d);
    }

    // Check zrip(512) unaligned vs zrip(1024) unaligned vs DFT(512) vs DFT(1024) unaligned!
    {
        FFTSetup s10 = vDSP_create_fftsetup(10, kFFTRadix2);
        vDSP_DFT_Setup d512 = vDSP_DFT_zrop_CreateSetup(NULL, 512, vDSP_DFT_FORWARD);
        vDSP_DFT_Setup d1024 = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_FORWARD);
        float *ir = alloc64(520), *ii = alloc64(520);
        uint32_t rng = 0x11112222u;
        for (int i = 0; i < 512; i++) {
            rng = rng*1664525u+1013904223u; ir[i] = (float)(int32_t)rng*(1.0f/2147483648.0f);
            rng = rng*1664525u+1013904223u; ii[i] = (float)(int32_t)rng*(1.0f/2147483648.0f);
        }
        // Compare DFT(512, 64B) vs zrip(512, 16B)!
        float *r1 = alloc64(520), *i1 = alloc64(520), *r2 = alloc64(520), *i2 = alloc64(520);
        vDSP_DFT_Execute(d512, ir, ii, r1, i1);
        memcpy(r2 + 4, ir, 256*4); memcpy(i2 + 4, ii, 256*4);
        DSPSplitComplex sc2 = {r2 + 4, i2 + 4};
        vDSP_fft_zrip(s10, &sc2, 1, 9, kFFTDirection_Forward);
        int d = 0;
        for (int i = 0; i < 256; i++) { if (f2u(r1[i])!=f2u(r2[4+i])) d++; if (f2u(i1[i])!=f2u(i2[4+i])) d++; }
        printf("DFT(512, 64B) vs zrip(512, 16B): diffs=%d\n", d);

        // Compare DFT(1024, 16B) vs zrip(1024, 16B)!
        vDSP_DFT_Execute(d1024, ir, ii, r1 + 4, i1 + 4);
        memcpy(r2 + 4, ir, 512*4); memcpy(i2 + 4, ii, 512*4);
        vDSP_fft_zrip(s10, &sc2, 1, 10, kFFTDirection_Forward);
        d = 0;
        for (int i = 0; i < 512; i++) { if (f2u(r1[4+i])!=f2u(r2[4+i])) d++; if (f2u(i1[4+i])!=f2u(i2[4+i])) d++; }
        printf("DFT(1024, 16B) vs zrip(1024, 16B): diffs=%d\n", d);

        free(ir); free(ii); free(r1); free(i1); free(r2); free(i2);
        vDSP_DFT_DestroySetup(d512); vDSP_DFT_DestroySetup(d1024); vDSP_destroy_fftsetup(s10);
    }

    // Check stride != 1 on vDSP_fft_zrip(N=8..256)!
    {
        FFTSetup s8 = vDSP_create_fftsetup(8, kFFTRadix2);
        int ns[] = {8, 16, 32, 64, 128, 256};
        for (int si = 0; si < 6; si++) {
            int N = ns[si], half = N / 2, log2n = __builtin_ctz(N);
            float *r1 = alloc64(half * 4), *i1 = alloc64(half * 4);
            float *r2 = alloc64(half * 4), *i2 = alloc64(half * 4);
            uint32_t rng = 0x55550000u + N;
            for (int i = 0; i < half; i++) {
                rng = rng*1664525u+1013904223u; r1[i] = r2[i*3] = (float)(int32_t)rng*(1.0f/2147483648.0f);
                rng = rng*1664525u+1013904223u; i1[i] = i2[i*3] = (float)(int32_t)rng*(1.0f/2147483648.0f);
            }
            DSPSplitComplex c1 = {r1, i1}, c2 = {r2, i2};
            vDSP_fft_zrip(s8, &c1, 1, log2n, kFFTDirection_Forward);
            vDSP_fft_zrip(s8, &c2, 3, log2n, kFFTDirection_Forward);
            int d = 0;
            for (int i = 0; i < half; i++) { if (f2u(r1[i])!=f2u(r2[i*3])) d++; if (f2u(i1[i])!=f2u(i2[i*3])) d++; }
            printf("zrip(%3d) stride=1 vs stride=3 diffs: %d\n", N, d);
            free(r1); free(i1); free(r2); free(i2);
        }
        vDSP_destroy_fftsetup(s8);
    }

    // Check double-precision sin/cos midpoint proximity for W16, W20, W32, W320, W512!
    printf("\nCheck float32 tan(pi/2) & cos(pi/2):\n");
    printf("  cos(pi/2)=%08x tan(pi/2)=%08x\n", f2u((float)cos(M_PI/2.0)), f2u((float)tan(M_PI/2.0)));

    // Dump exact Q1 tables to a scratch header file for clean inspection!
    FILE *fp = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half2_vdsp_fft/tw_tables_dump.txt", "w");
    fprintf(fp, "// N=1024 Q1 (k=0..256)\n");
    for (int k = 0; k <= 256; k++) fprintf(fp, "{0x%08xu, 0x%08xu},%s", c1024[k], s1024[k], ((k+1)%4==0)?"\n":" ");
    fprintf(fp, "\n// N=640 Q1 (k=0..160)\n");
    for (int k = 0; k <= 160; k++) fprintf(fp, "{0x%08xu, 0x%08xu},%s", c640[k], s640[k], ((k+1)%4==0)?"\n":" ");
    fprintf(fp, "\n");
    fclose(fp);
    printf("Wrote tw_tables_dump.txt\n");
    return 0;
}
