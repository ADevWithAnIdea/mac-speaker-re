#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void dump_all_twiddle_diffs_256(void) {
    int N = 256, half = 128, q = 64;
    FFTSetup s256 = vDSP_create_fftsetup(8, kFFTRadix2);
    float r[128] = {0}, im[128] = {0};
    im[0] = 1.0f;
    DSPSplitComplex c = {r, im};
    vDSP_fft_zrip(s256, &c, 1, 8, kFFTDirection_Forward);

    // Also get N=128, N=64, N=32, N=16, N=8
    float r128[64] = {0}, i128[64] = {0}; i128[0] = 1.0f;
    DSPSplitComplex c128 = {r128, i128};
    vDSP_fft_zrip(s256, &c128, 1, 7, kFFTDirection_Forward);

    int sub_diffs = 0;
    for (int k = 1; k < 32; k++) {
        if (f2u(r128[k]) != f2u(r[2*k]) || f2u(i128[k]) != f2u(im[2*k])) {
            sub_diffs++;
            printf("  sub-diff k128=%d: 128=(%08x,%08x) 256[2k]=(%08x,%08x)\n",
                   k, f2u(r128[k]*0.5f), f2u(-i128[k]*0.5f), f2u(r[2*k]*0.5f), f2u(-im[2*k]*0.5f));
        }
    }
    printf("N=128 vs N=256[2k] diffs: %d\n", sub_diffs);

    // Check against:
    // 1. (float)cos((double)k * (double)(float)(2*M_PI/256))
    // 2. cosf(k * (float)(2*M_PI/256))
    // 3. __sincosf(k * (float)(2*M_PI/256))
    // 4. float recurrence / double-angle / sinf(x), cosf(x)
    // 5. cosf(2*M_PI*k/256) with double angle cast to float
    // 6. half-angle / complex mult from smaller angles!
    float step_f = (float)(2.0 * M_PI / N);
    printf("Checking ALL k=1..63 of N=256 against candidates:\n");
    int d_dbl_stepf = 0, d_f_stepf = 0, d_sincos = 0, d_dbl = 0;
    for (int k = 1; k < q; k++) {
        float cr = r[k] * 0.5f, sr = -im[k] * 0.5f;
        float cd_sf = (float)cos((double)k * (double)step_f);
        float sd_sf = (float)sin((double)k * (double)step_f);
        volatile float ang = (float)k * step_f;
        float cf_sf = cosf(ang), sf_sf = sinf(ang);
        float ssc, csc; __sincosf((float)k * step_f, &ssc, &csc);
        float cd = (float)cos(2.0 * M_PI * k / N), sd = (float)sin(2.0 * M_PI * k / N);

        int m1 = (f2u(cr) != f2u(cd_sf) || f2u(sr) != f2u(sd_sf));
        int m2 = (f2u(cr) != f2u(cf_sf) || f2u(sr) != f2u(sf_sf));
        int m3 = (f2u(cr) != f2u(csc) || f2u(sr) != f2u(ssc));
        int m4 = (f2u(cr) != f2u(cd) || f2u(sr) != f2u(sd));
        d_dbl_stepf += m1; d_f_stepf += m2; d_sincos += m3; d_dbl += m4;
        if (m1 || m2 || m3) {
            printf("  k=%2d: act=(%08x,%08x) dbl(k*sf)=(%08x,%08x) cosf/sinf=(%08x,%08x) sincosf=(%08x,%08x)\n",
                   k, f2u(cr), f2u(sr), f2u(cd_sf), f2u(sd_sf), f2u(cf_sf), f2u(sf_sf), f2u(csc), f2u(ssc));
        }
    }
    printf("N=256 totals: dbl(k*sf)=%d cosf/sinf=%d sincosf=%d dbl=%d\n", d_dbl_stepf, d_f_stepf, d_sincos, d_dbl);
    vDSP_destroy_fftsetup(s256);
}

static void inspect_n8_exact_formula(void) {
    printf("\n=== N=8 exact butterfly & unpack probe ===\n");
    FFTSetup setup = vDSP_create_fftsetup(3, kFFTRadix2);
    // Test N=8 FWD on a single case where zip+unpack differed!
    // in_r = {0.3f, -0.7f, 0.5f, 0.9f}, in_i = {-0.2f, 0.4f, -0.8f, 0.1f}
    float in_r[4] = {0.3f, -0.7f, 0.5f, 0.9f};
    float in_i[4] = {-0.2f, 0.4f, -0.8f, 0.1f};
    float ref_r[4], ref_i[4], z_r[4], z_i[4];

    memcpy(ref_r, in_r, 16); memcpy(ref_i, in_i, 16);
    DSPSplitComplex ref = {ref_r, ref_i};
    vDSP_fft_zrip(setup, &ref, 1, 3, kFFTDirection_Forward);

    memcpy(z_r, in_r, 16); memcpy(z_i, in_i, 16);
    DSPSplitComplex zc = {z_r, z_i};
    vDSP_fft_zip(setup, &zc, 1, 2, kFFTDirection_Forward);

    // Print z[0..3]
    for (int i = 0; i < 4; i++) {
        printf("  z[%d] = (%.9g %08x, %.9g %08x)\n", i, z_r[i], f2u(z_r[i]), z_i[i], f2u(z_i[i]));
    }
    // Check k=1, m=3 with c = 0x3f3504f3 and ALL possible formulas!
    float ar = z_r[1] + z_r[3], ai = z_i[1] - z_i[3];
    float br = z_i[1] + z_i[3], bi = z_r[3] - z_r[1];
    float c3 = 0.70710676908493041992f; // 0x3f3504f3
    float c4 = 0.70710682868957519531f; // 0x3f3504f4
    printf("  ref[1]=(%08x, %08x) ref[3]=(%08x, %08x)\n", f2u(ref_r[1]), f2u(ref_i[1]), f2u(ref_r[3]), f2u(ref_i[3]));

    // Formula A: c3*br + c3*bi, c3*bi - c3*br
    { float tr = c3*br + c3*bi, ti = c3*bi - c3*br;
      printf("  A(c3*br+c3*bi):     [1]=(%08x,%08x) [3]=(%08x,%08x)\n", f2u(ar+tr), f2u(ai+ti), f2u(ar-tr), f2u(ti-ai)); }
    // Formula B: c3*(br+bi), c3*(bi-br)
    { float tr = c3*(br + bi), ti = c3*(bi - br);
      printf("  B(c3*(br+bi)):      [1]=(%08x,%08x) [3]=(%08x,%08x)\n", f2u(ar+tr), f2u(ai+ti), f2u(ar-tr), f2u(ti-ai)); }
    // Formula C: c3*br + c4*bi, c3*bi - c4*br
    { float tr = c3*br + c4*bi, ti = c3*bi - c4*br;
      printf("  C(c3,c4 non-fma):   [1]=(%08x,%08x) [3]=(%08x,%08x)\n", f2u(ar+tr), f2u(ai+ti), f2u(ar-tr), f2u(ti-ai)); }
    // Formula D: fmaf(c3, br, c3*bi), fmaf(c3, bi, -c3*br)
    { float tr = fmaf(c3, br, c3*bi), ti = fmaf(c3, bi, -(c3*br));
      printf("  D(c3,c3 fma1):      [1]=(%08x,%08x) [3]=(%08x,%08x)\n", f2u(ar+tr), f2u(ai+ti), f2u(ar-tr), f2u(ti-ai)); }
    // Formula E: fmaf(c3, bi, c3*br), fmaf(-c3, br, c3*bi)
    { float tr = fmaf(c3, bi, c3*br), ti = fmaf(-c3, br, c3*bi);
      printf("  E(c3,c3 fma2):      [1]=(%08x,%08x) [3]=(%08x,%08x)\n", f2u(ar+tr), f2u(ai+ti), f2u(ar-tr), f2u(ti-ai)); }
    // Formula F: fmaf(c3, br, c4*bi), fmaf(c3, bi, -c4*br)
    { float tr = fmaf(c3, br, c4*bi), ti = fmaf(c3, bi, -(c4*br));
      printf("  F(c3,c4 fma1):      [1]=(%08x,%08x) [3]=(%08x,%08x)\n", f2u(ar+tr), f2u(ai+ti), f2u(ar-tr), f2u(ti-ai)); }
    // Formula G: fmaf(c4, bi, c3*br), fmaf(-c4, br, c3*bi)
    { float tr = fmaf(c4, bi, c3*br), ti = fmaf(-c4, br, c3*bi);
      printf("  G(c3,c4 fma2):      [1]=(%08x,%08x) [3]=(%08x,%08x)\n", f2u(ar+tr), f2u(ai+ti), f2u(ar-tr), f2u(ti-ai)); }

    // Also test direct 1000-trial check of Formula B vs C vs F vs G on N=8 FWD & INV!
    int df_B = 0, df_C = 0, df_D = 0, df_E = 0, di_B = 0, di_C = 0, di_D = 0;
    float cq = cosf((float)(M_PI/2)), sq = 1.0f;
    uint32_t rng = 0x11223344u;
    for (int t = 0; t < 1000; t++) {
        for (int i = 0; i < 4; i++) {
            rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        // FWD
        memcpy(ref_r, in_r, 16); memcpy(ref_i, in_i, 16);
        vDSP_fft_zrip(setup, &ref, 1, 3, kFFTDirection_Forward);
        memcpy(z_r, in_r, 16); memcpy(z_i, in_i, 16);
        vDSP_fft_zip(setup, &zc, 1, 2, kFFTDirection_Forward);

        float u_r[4], u_i[4];
        // Test B: c3*(br+bi), c3*(bi-br)
        u_r[0] = (z_r[0]+z_i[0])*2.0f; u_i[0] = (z_r[0]-z_i[0])*2.0f;
        {
            float ar1 = z_r[1]+z_r[3], ai1 = z_i[1]-z_i[3], br1 = z_i[1]+z_i[3], bi1 = z_r[3]-z_r[1];
            float tr1 = c3*(br1+bi1), ti1 = c3*(bi1-br1);
            u_r[1] = ar1+tr1; u_i[1] = ai1+ti1; u_r[3] = ar1-tr1; u_i[3] = ti1-ai1;
            float ar2 = z_r[2]+z_r[2], ai2 = 0.0f, br2 = z_i[2]+z_i[2], bi2 = 0.0f;
            float tr2 = cq*br2 + sq*bi2, ti2 = cq*bi2 - sq*br2;
            u_r[2] = ar2 - tr2; u_i[2] = ti2 - ai2;
            for (int i=0;i<4;i++) { if (f2u(u_r[i])!=f2u(ref_r[i])) df_B++; if (f2u(u_i[i])!=f2u(ref_i[i])) df_B++; }
        }
        // Test C: c3, c4 non-fma
        {
            float ar1 = z_r[1]+z_r[3], ai1 = z_i[1]-z_i[3], br1 = z_i[1]+z_i[3], bi1 = z_r[3]-z_r[1];
            float tr1 = c3*br1 + c4*bi1, ti1 = c3*bi1 - c4*br1;
            u_r[1] = ar1+tr1; u_i[1] = ai1+ti1; u_r[3] = ar1-tr1; u_i[3] = ti1-ai1;
            for (int i=0;i<4;i++) { if (f2u(u_r[i])!=f2u(ref_r[i])) df_C++; if (f2u(u_i[i])!=f2u(ref_i[i])) df_C++; }
        }
        // Test D: c3, c3 fma1
        {
            float ar1 = z_r[1]+z_r[3], ai1 = z_i[1]-z_i[3], br1 = z_i[1]+z_i[3], bi1 = z_r[3]-z_r[1];
            float tr1 = fmaf(c3, br1, c3*bi1), ti1 = fmaf(c3, bi1, -(c3*br1));
            u_r[1] = ar1+tr1; u_i[1] = ai1+ti1; u_r[3] = ar1-tr1; u_i[3] = ti1-ai1;
            for (int i=0;i<4;i++) { if (f2u(u_r[i])!=f2u(ref_r[i])) df_D++; if (f2u(u_i[i])!=f2u(ref_i[i])) df_D++; }
        }
        // Test E: c3, c3 fma2
        {
            float ar1 = z_r[1]+z_r[3], ai1 = z_i[1]-z_i[3], br1 = z_i[1]+z_i[3], bi1 = z_r[3]-z_r[1];
            float tr1 = fmaf(c3, bi1, c3*br1), ti1 = fmaf(-c3, br1, c3*bi1);
            u_r[1] = ar1+tr1; u_i[1] = ai1+ti1; u_r[3] = ar1-tr1; u_i[3] = ti1-ai1;
            for (int i=0;i<4;i++) { if (f2u(u_r[i])!=f2u(ref_r[i])) df_E++; if (f2u(u_i[i])!=f2u(ref_i[i])) df_E++; }
        }

        // INV
        memcpy(ref_r, in_r, 16); memcpy(ref_i, in_i, 16);
        vDSP_fft_zrip(setup, &ref, 1, 3, kFFTDirection_Inverse);
        for (int mode = 0; mode < 3; mode++) {
            float pr[4], pi[4];
            pr[0] = in_r[0] + in_i[0]; pi[0] = in_r[0] - in_i[0];
            float ar1 = in_r[1]+in_r[3], ai1 = in_i[1]-in_i[3], dr1 = in_r[1]-in_r[3], di1 = in_i[1]+in_i[3];
            float tr1, ti1;
            if (mode == 0) { tr1 = c3*(di1+dr1); ti1 = c3*(dr1-di1); }
            else if (mode == 1) { tr1 = c3*di1 + c4*dr1; ti1 = c3*dr1 - c4*di1; }
            else { tr1 = fmaf(c3, di1, c3*dr1); ti1 = fmaf(c3, dr1, -(c3*di1)); }
            pr[1] = ar1 - tr1; pi[1] = ai1 + ti1; pr[3] = ar1 + tr1; pi[3] = ti1 - ai1;
            float ar2 = in_r[2]+in_r[2], ai2 = 0.0f, dr2 = 0.0f, di2 = in_i[2]+in_i[2];
            float tr2 = cq*di2 + sq*dr2, ti2 = cq*dr2 - sq*di2;
            pr[2] = ar2 + tr2; pi[2] = ti2 - ai2;
            DSPSplitComplex pc = {pr, pi};
            vDSP_fft_zip(setup, &pc, 1, 2, kFFTDirection_Inverse);
            int *cnt = (mode==0)?&di_B:(mode==1)?&di_C:&di_D;
            for (int i=0;i<4;i++) { if (f2u(pr[i])!=f2u(ref_r[i])) (*cnt)++; if (f2u(pi[i])!=f2u(ref_i[i])) (*cnt)++; }
        }
    }
    printf("N=8 (1000 trials): FWD B=%d C=%d D=%d E=%d | INV B=%d C=%d D=%d\n",
           df_B, df_C, df_D, df_E, di_B, di_C, di_D);
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    dump_all_twiddle_diffs_256();
    inspect_n8_exact_formula();
    return 0;
}
