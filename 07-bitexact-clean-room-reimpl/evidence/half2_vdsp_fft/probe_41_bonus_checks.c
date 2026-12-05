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

static void fft4(const float *ir, const float *ii, int stride, float *or_, float *oi, int inv) {
    float a0r = ir[0] + ir[2*stride], a0i = ii[0] + ii[2*stride];
    float a1r = ir[0] - ir[2*stride], a1i = ii[0] - ii[2*stride];
    float b0r = ir[stride] + ir[3*stride], b0i = ii[stride] + ii[3*stride];
    float b1r = ir[stride] - ir[3*stride], b1i = ii[stride] - ii[3*stride];
    or_[0] = a0r + b0r; oi[0] = a0i + b0i;
    or_[2] = a0r - b0r; oi[2] = a0i - b0i;
    if (!inv) { or_[1] = a1r + b1i; oi[1] = a1i - b1r; or_[3] = a1r - b1i; oi[3] = a1i + b1r; }
    else      { or_[1] = a1r - b1i; oi[1] = a1i + b1r; or_[3] = a1r + b1i; oi[3] = a1i - b1r; }
}

static void fft8(const float *ir, const float *ii, int stride, float *xr, float *xi, int inv) {
    float er[4], ei[4], or_[4], oi[4];
    fft4(ir, ii, stride * 2, er, ei, inv);
    fft4(ir + stride, ii + stride, stride * 2, or_, oi, inv);
    const float s2 = (float)M_SQRT1_2;
    xr[0] = er[0] + or_[0]; xi[0] = ei[0] + oi[0];
    xr[4] = er[0] - or_[0]; xi[4] = ei[0] - oi[0];
    if (!inv) {
        xr[2] = er[2] + oi[2]; xi[2] = ei[2] - or_[2];
        xr[6] = er[2] - oi[2]; xi[6] = ei[2] + or_[2];
        float t1r = s2*(or_[1]+oi[1]), t1i = s2*(oi[1]-or_[1]);
        xr[1] = er[1]+t1r; xi[1] = ei[1]+t1i; xr[5] = er[1]-t1r; xi[5] = ei[1]-t1i;
        float t3r = s2*(oi[3]-or_[3]), t3i = -s2*(or_[3]+oi[3]);
        xr[3] = er[3]+t3r; xi[3] = ei[3]+t3i; xr[7] = er[3]-t3r; xi[7] = ei[3]-t3i;
    } else {
        xr[2] = er[2] - oi[2]; xi[2] = ei[2] + or_[2];
        xr[6] = er[2] + oi[2]; xi[6] = ei[2] - or_[2];
        float t1r = s2*(or_[1]-oi[1]), t1i = s2*(oi[1]+or_[1]);
        xr[1] = er[1]+t1r; xi[1] = ei[1]+t1i; xr[5] = er[1]-t1r; xi[5] = ei[1]-t1i;
        float t3r = -s2*(or_[3]+oi[3]), t3i = s2*(or_[3]-oi[3]);
        xr[3] = er[3]+t3r; xi[3] = ei[3]+t3i; xr[7] = er[3]-t3r; xi[7] = ei[3]-t3i;
    }
}

static void fft_r4(int M, const float *ir, const float *ii, int stride, float *xr, float *xi, int inv, int is_outer) {
    if (M == 4) { fft4(ir, ii, stride, xr, xi, inv); return; }
    if (M == 8) { fft8(ir, ii, stride, xr, xi, inv); return; }
    int q = M / 4;
    float f0r[128], f0i[128], f1r[128], f1i[128], f2r[128], f2i[128], f3r[128], f3i[128];
    fft_r4(q, ir + 0*stride, ii + 0*stride, stride * 4, f0r, f0i, inv, 0);
    fft_r4(q, ir + 1*stride, ii + 1*stride, stride * 4, f1r, f1i, inv, 0);
    fft_r4(q, ir + 2*stride, ii + 2*stride, stride * 4, f2r, f2i, inv, 0);
    fft_r4(q, ir + 3*stride, ii + 3*stride, stride * 4, f3r, f3i, inv, 0);
    const float s2 = (float)M_SQRT1_2;
    for (int k = 0; k < q; k++) {
        float a0r = f0r[k], a0i = f0i[k];
        if (k == 0) {
            float t0r = a0r+f2r[0], t0i = a0i+f2i[0], t1r = a0r-f2r[0], t1i = a0i-f2i[0];
            float t2r = f1r[0]+f3r[0], t2i = f1i[0]+f3i[0], t3r = f1r[0]-f3r[0], t3i = f1i[0]-f3i[0];
            xr[0]=t0r+t2r; xi[0]=t0i+t2i; xr[2*q]=t0r-t2r; xi[2*q]=t0i-t2i;
            if (!inv) { xr[q]=t1r+t3i; xi[q]=t1i-t3r; xr[3*q]=t1r-t3i; xi[3*q]=t1i+t3r; }
            else      { xr[q]=t1r-t3i; xi[q]=t1i+t3r; xr[3*q]=t1r+t3i; xi[3*q]=t1i-t3r; }
            continue;
        }
        if (k == q / 2 && !is_outer) {
            float t0r = !inv ? (a0r+f2i[k]) : (a0r-f2i[k]);
            float t0i = !inv ? (a0i-f2r[k]) : (a0i+f2r[k]);
            float t1r = !inv ? (a0r-f2i[k]) : (a0r+f2i[k]);
            float t1i = !inv ? (a0i+f2r[k]) : (a0i-f2r[k]);
            float u1r = !inv ? (f1r[k]+f1i[k]) : (f1r[k]-f1i[k]);
            float u1i = !inv ? (f1i[k]-f1r[k]) : (f1i[k]+f1r[k]);
            float u3r = !inv ? (f3r[k]-f3i[k]) : (f3r[k]+f3i[k]);
            float u3i = !inv ? (f3i[k]+f3r[k]) : (f3i[k]-f3r[k]);
            float t2r = u1r-u3r, t2i = u1i-u3i, t3r = u1r+u3r, t3i = u1i+u3i;
            xr[k]=fmaf(s2,t2r,t0r); xi[k]=fmaf(s2,t2i,t0i);
            xr[k+2*q]=fmaf(-s2,t2r,t0r); xi[k+2*q]=fmaf(-s2,t2i,t0i);
            if (!inv) { xr[k+q]=fmaf(s2,t3i,t1r); xi[k+q]=fmaf(-s2,t3r,t1i); xr[k+3*q]=fmaf(-s2,t3i,t1r); xi[k+3*q]=fmaf(s2,t3r,t1i); }
            else      { xr[k+q]=fmaf(-s2,t3i,t1r); xi[k+q]=fmaf(s2,t3r,t1i); xr[k+3*q]=fmaf(s2,t3i,t1r); xi[k+3*q]=fmaf(-s2,t3r,t1i); }
            continue;
        }
        double ang1 = 2.0 * M_PI * k / M;
        float t1 = (float)tan(ang1), t2 = (float)tan(2*ang1), t3 = (float)tan(3*ang1);
        float c1 = (float)cos(ang1), c2 = (float)cos(2*ang1);
        float R  = (float)(cos(3*ang1) / cos(ang1));
        if (inv) { t1 = -t1; t2 = -t2; t3 = -t3; }
        float u1r = fmaf(t1, f1i[k], f1r[k]), u1i = fmaf(-t1, f1r[k], f1i[k]);
        float u2r = fmaf(t2, f2i[k], f2r[k]), u2i = fmaf(-t2, f2r[k], f2i[k]);
        float u3r = fmaf(t3, f3i[k], f3r[k]), u3i = fmaf(-t3, f3r[k], f3i[k]);
        float t0r = fmaf(c2, u2r, a0r), t0i = fmaf(c2, u2i, a0i);
        float t1r = fmaf(-c2, u2r, a0r), t1i = fmaf(-c2, u2i, a0i);
        float t2r = fmaf(R, u3r, u1r), t2i = fmaf(R, u3i, u1i);
        float t3r = fmaf(-R, u3r, u1r), t3i = fmaf(-R, u3i, u1i);
        xr[k] = fmaf(c1, t2r, t0r); xi[k] = fmaf(c1, t2i, t0i);
        xr[k+2*q] = fmaf(-c1, t2r, t0r); xi[k+2*q] = fmaf(-c1, t2i, t0i);
        if (!inv) { xr[k+q] = fmaf(c1, t3i, t1r); xi[k+q] = fmaf(-c1, t3r, t1i); xr[k+3*q] = fmaf(-c1, t3i, t1r); xi[k+3*q] = fmaf(c1, t3r, t1i); }
        else      { xr[k+q] = fmaf(-c1, t3i, t1r); xi[k+q] = fmaf(c1, t3r, t1i); xr[k+3*q] = fmaf(c1, t3i, t1r); xi[k+3*q] = fmaf(-c1, t3r, t1i); }
    }
}

int main(void) {
    // 1. Check M=256 and M=512 (unaligned +16B) vDSP_fft_zip vs fft_r4!
    FFTSetup s10 = vDSP_create_fftsetup(10, kFFTRadix2);
    int ms[] = {256, 512};
    for (int mi = 0; mi < 2; mi++) {
        int M = ms[mi], log2m = __builtin_ctz(M);
        float *ir = alloc64(M+16), *ii = alloc64(M+16), *xr = alloc64(M+16), *xi = alloc64(M+16);
        uint32_t rng = 0x11220000u + M;
        for (int i = 0; i < M; i++) {
            rng = rng*1664525u+1013904223u; ir[4+i] = (float)(int32_t)rng*(1.0f/2147483648.0f);
            rng = rng*1664525u+1013904223u; ii[4+i] = (float)(int32_t)rng*(1.0f/2147483648.0f);
        }
        fft_r4(M, ir + 4, ii + 4, 1, xr, xi, 0, 1);
        DSPSplitComplex sc = {ir + 4, ii + 4};
        vDSP_fft_zip(s10, &sc, 1, log2m, kFFTDirection_Forward);
        int d = 0;
        for (int i = 0; i < M; i++) { if (f2u(ir[4+i])!=f2u(xr[i])) d++; if (f2u(ii[4+i])!=f2u(xi[i])) d++; }
        printf("vDSP_fft_zip(M=%3d, 16B) vs fft_r4(is_outer=1): diffs=%d/%d\n", M, d, 2*M);
        free(ir); free(ii); free(xr); free(xi);
    }

    // 2. Check stride=3 on zrip(32..256): does FMA unpack match stride=3?!
    int ns[] = {8, 16, 32, 64, 128, 256};
    for (int si = 0; si < 6; si++) {
        int N = ns[si], half = N / 2, q = N / 4, log2n = __builtin_ctz(N);
        float *ir = alloc64(half*4), *ii = alloc64(half*4), *zr = alloc64(half+16), *zi = alloc64(half+16);
        // Get exact twiddles from stride=1 x[1]=1
        float tw_c[65], tw_s[65];
        {
            float *tr = alloc64(half+16), *ti = alloc64(half+16); ti[0] = 1.0f;
            DSPSplitComplex sc = {tr, ti};
            vDSP_fft_zrip(s10, &sc, 1, log2n, kFFTDirection_Forward);
            for (int k=1;k<q;k++) { tw_c[k]=tr[k]*0.5f; tw_s[k]=-ti[k]*0.5f; }
            tw_c[q] = -tr[q]*0.5f; tw_s[q] = -ti[q]*0.5f;
            free(tr); free(ti);
        }
        uint32_t rng = 0x55550000u + N;
        for (int i = 0; i < half; i++) {
            rng = rng*1664525u+1013904223u; ir[i*3] = (float)(int32_t)rng*(1.0f/2147483648.0f);
            rng = rng*1664525u+1013904223u; ii[i*3] = (float)(int32_t)rng*(1.0f/2147483648.0f);
        }
        fft_r4(half, ir, ii, 3, zr, zi, 0, 1);
        float ur[128], ui[128];
        ur[0] = (zr[0]+zi[0])*2.0f; ui[0] = (zr[0]-zi[0])*2.0f;
        for (int k = 1; k <= q; k++) {
            int m = half - k;
            float ar = zr[k]+zr[m], ai = zi[k]-zi[m], br = zi[k]+zi[m], bi = zr[m]-zr[k];
            float c = tw_c[k], s = tw_s[k];
            float tr = fmaf(c, br, s*bi), ti = fmaf(c, bi, -(s*br));
            ur[k] = ar+tr; ui[k] = ai+ti; ur[m] = ar-tr; ui[m] = ti-ai;
        }
        DSPSplitComplex sc = {ir, ii};
        vDSP_fft_zrip(s10, &sc, 3, log2n, kFFTDirection_Forward);
        int d = 0;
        for (int i = 0; i < half; i++) { if (f2u(ir[i*3])!=f2u(ur[i])) d++; if (f2u(ii[i*3])!=f2u(ui[i])) d++; }
        printf("zrip(%3d) stride=3 vs fft_r4 + FMA_unpack: diffs=%d/%d\n", N, d, N);
        free(ir); free(ii); free(zr); free(zi);
    }

    vDSP_destroy_fftsetup(s10);
    return 0;
}
