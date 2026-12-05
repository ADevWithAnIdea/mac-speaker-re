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

static void probe_x0(int N) {
    int half = N / 2;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *out_r = alloc64(half + 16), *out_i = alloc64(half + 16);

    printf("=== N=%d (64B) impulse in_r[0]=1 (x[0]=1) ===\n", N);
    in_r[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, out_r, out_i);
    int non2 = 0, non0 = 0;
    for (int k = 1; k < half; k++) {
        if (f2u(out_r[k]) != 0x40000000u) non2++;
        if (out_i[k] != 0.0f) non0++;
    }
    printf("  re != 2.0: %d/%d, im != 0.0: %d/%d\n", non2, half-1, non0, half-1);
    for (int k = 0; k < 20; k++) {
        printf("  k=%2d: (%08x, %08x) = (%.9g, %.9g)\n", k, f2u(out_r[k]), f2u(out_i[k]), out_r[k], out_i[k]);
    }

    printf("=== N=%d (64B) impulse in_i[0]=1 (x[1]=1) — check k=1..16 twiddles ===\n", N);
    in_r[0] = 0.0f; in_i[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, out_r, out_i);
    int d_dbl = 0, d_cosf = 0;
    float step_f = (float)(2.0 * M_PI / N);
    for (int k = 1; k < half; k++) {
        float cr = out_r[k] * 0.5f, sr = -out_i[k] * 0.5f;
        float cd = (float)cos(2.0*M_PI*k/N), sd = (float)sin(2.0*M_PI*k/N);
        float cf = cosf(k * step_f), sf = sinf(k * step_f);
        if (f2u(cr) != f2u(cd) || f2u(sr) != f2u(sd)) d_dbl++;
        if (f2u(cr) != f2u(cf) || f2u(sr) != f2u(sf)) d_cosf++;
    }
    printf("  twiddles vs dbl: %d/%d, vs cosf(k*step_f): %d/%d\n", d_dbl, half-1, d_cosf, half-1);
    for (int k = 1; k <= 8; k++) {
        float cr = out_r[k]*0.5f, sr = -out_i[k]*0.5f;
        printf("  k=%2d: act=(%08x,%08x) dbl=(%08x,%08x) cosf=(%08x,%08x)\n",
               k, f2u(cr), f2u(sr),
               f2u((float)cos(2*M_PI*k/N)), f2u((float)sin(2*M_PI*k/N)),
               f2u(cosf(k*step_f)), f2u(sinf(k*step_f)));
    }

    // ALSO test: in_r[0]=a, in_i[0]=b -> out[k] = 2*a + 2*b*W_N^k!
    // Check if out[k] uses FMA or non-FMA, or (1 - iW)*(a+ib) + (1 + iW)*(a-ib)!
    printf("=== N=%d (64B) in_r[0]=0.3f, in_i[0]=0.7f -> k=1..8 ===\n", N);
    in_r[0] = 0.3f; in_i[0] = 0.7f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, out_r, out_i);
    for (int k = 1; k <= 8; k++) {
        float c = (float)cos(2*M_PI*k/N), s = (float)sin(2*M_PI*k/N);
        // Formula 0 (standard unpack): ar = 0.6, br = 1.4, tr = c*1.4, ti = -s*1.4 -> out = (0.6 + c*1.4, -s*1.4)
        float f0r = 0.6f + c*1.4f, f0i = -(s*1.4f);
        // Formula 1 (FMA unpack): fmaf(c, 1.4, 0.6)
        float f1r = fmaf(c, 1.4f, 0.6f);
        // Formula 2 (AMX matrix multiply directly with [1 - iW, 1 + iW]):
        //   Z[k] = (0.3, 0.7), conj(Z[m]) = (0.3, -0.7)
        //   out_r = (1-s)*0.3 + c*0.7 + (1+s)*0.3 + c*0.7 ...
        float f2r = fmaf(1.0f-s, 0.3f, 0.0f); f2r = fmaf(c, 0.7f, f2r); f2r = fmaf(1.0f+s, 0.3f, f2r); f2r = fmaf(c, 0.7f, f2r);
        printf("  k=%2d: act=(%08x,%08x) nf=(%08x,%08x) fma=(%08x) f2=(%08x)\n",
               k, f2u(out_r[k]), f2u(out_i[k]), f2u(f0r), f2u(f0i), f2u(f1r), f2u(f2r));
    }

    vDSP_DFT_DestroySetup(r_fwd);
    free(in_r); free(in_i); free(out_r); free(out_i);
}

int main(void) {
    probe_x0(640);
    probe_x0(1024);
    return 0;
}
