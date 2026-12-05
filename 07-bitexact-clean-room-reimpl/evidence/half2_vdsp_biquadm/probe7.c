#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static void gen_audio(float *buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        int32_t v = (int32_t)s;
        buf[i] = (float)v * (1.0f / 2147483648.0f) * 0.5f;
    }
}

static void fill_coeffs(double *coeffs, size_t n_sec, size_t n_ch) {
    for (size_t s = 0; s < n_sec; s++) {
        for (size_t c = 0; c < n_ch; c++) {
            double f0 = 80.0 + 37.3 * (double)s + 19.7 * (double)c;
            double fs = 48000.0;
            double w0 = 2.0 * M_PI * f0 / fs;
            double Q = 4.0 + 0.7 * (double)s + 0.3 * (double)c;
            double A = 1.4142135623730951 + 0.05 * (double)s - 0.03 * (double)c;
            double alpha = sin(w0) / (2.0 * Q);
            double a0 = 1.0 + alpha / A;
            double *dst = coeffs + (s * n_ch + c) * 5;
            dst[0] = (1.0 + alpha * A) / a0;
            dst[1] = (-2.0 * cos(w0)) / a0;
            dst[2] = (1.0 - alpha * A) / a0;
            dst[3] = (-2.0 * cos(w0)) / a0;
            dst[4] = (1.0 - alpha / A) / a0;
        }
    }
}

static void run_tdf2_1ch(const double *coeffs, size_t n_sec, size_t n_ch, size_t c,
                         const float *in, float *out, size_t n, int s2_v1) {
    float s1[32] = {0}, s2[32] = {0};
    for (size_t i = 0; i < n; i++) {
        float x = in[i];
        for (size_t s = 0; s < n_sec; s++) {
            const double *p = coeffs + (s * n_ch + c) * 5;
            float b0 = (float)p[0], b1 = (float)p[1], b2 = (float)p[2];
            float a1 = (float)p[3], a2 = (float)p[4];
            float y = fmaf(b0, x, s1[s]);
            s1[s] = fmaf(-a1, y, fmaf(b1, x, s2[s]));
            s2[s] = s2_v1 ? fmaf(b2, x, -a2 * y) : fmaf(-a2, y, b2 * x);
            x = y;
        }
        out[i] = x;
    }
}

static char classify_ch(const double *coeffs, size_t n_sec, size_t n_ch, size_t c,
                        const float *in, const float *got, vDSP_Stride iy, size_t n) {
    float v0[512], v1[512];
    run_tdf2_1ch(coeffs, n_sec, n_ch, c, in, v0, n, 0);
    run_tdf2_1ch(coeffs, n_sec, n_ch, c, in, v1, n, 1);
    int d0 = 0, d1 = 0;
    for (size_t i = 0; i < n; i++) {
        float g = got[i * (size_t)iy];
        if (f2u(g) != f2u(v0[i])) d0++;
        if (f2u(g) != f2u(v1[i])) d1++;
    }
    if (d0 == 0 && d1 == 0) return '=';
    if (d0 == 0) return '0'; /* vectorized TDF2 (s2 = fmaf(-a2, y, b2*x)) */
    if (d1 == 0) return '1'; /* scalar TDF2 (s2 = fmaf(b2, x, -a2*y)) */
    return 'T';              /* tier3 lookahead (or other) */
}

int main(void) {
    const size_t N = 128;
    float in_buf[8][128];
    for (size_t c = 0; c < 8; c++) gen_audio(in_buf[c], N, (uint32_t)(12345 + c * 997));

    double coeffs[4 * 8 * 5];

    printf("=== 1. Stride / Pointer-Adjacency Dispatch Matrix (S=4, N=128) ===\n");
    {
        float ilv_in[128 * 8], ilv_out[128 * 8];
        float pln_out[8][128];

        /* Case A: C=2, X interleaved (IX=2), Y planar (IY=1) */
        fill_coeffs(coeffs, 4, 2);
        for (size_t i = 0; i < N; i++) for (size_t c = 0; c < 2; c++) ilv_in[i*2+c] = in_buf[c][i];
        {
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 4, 2);
            const float *ins[2] = {ilv_in, ilv_in+1};
            float *outs[2] = {pln_out[0], pln_out[1]};
            vDSP_biquadm(st, ins, 2, outs, 1, N);
            vDSP_biquadm_DestroySetup(st);
            printf("C=2 X=ILV(2) Y=PLN(1): [%c %c]\n",
                   classify_ch(coeffs,4,2,0,in_buf[0],pln_out[0],1,N),
                   classify_ch(coeffs,4,2,1,in_buf[1],pln_out[1],1,N));
        }
        /* Case B: C=2, X planar (IX=1), Y interleaved (IY=2) */
        {
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 4, 2);
            const float *ins[2] = {in_buf[0], in_buf[1]};
            float *outs[2] = {ilv_out, ilv_out+1};
            vDSP_biquadm(st, ins, 1, outs, 2, N);
            vDSP_biquadm_DestroySetup(st);
            printf("C=2 X=PLN(1) Y=ILV(2): [%c %c]\n",
                   classify_ch(coeffs,4,2,0,in_buf[0],ilv_out,2,N),
                   classify_ch(coeffs,4,2,1,in_buf[1],ilv_out+1,2,N));
        }
        /* Case C: C=2, X adjacent (+1) with IX=4, Y adjacent (+1) with IY=4 */
        for (size_t i = 0; i < N; i++) for (size_t c = 0; c < 2; c++) ilv_in[i*4+c] = in_buf[c][i];
        {
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 4, 2);
            const float *ins[2] = {ilv_in, ilv_in+1};
            float *outs[2] = {ilv_out, ilv_out+1};
            vDSP_biquadm(st, ins, 4, outs, 4, N);
            vDSP_biquadm_DestroySetup(st);
            printf("C=2 X=ADJ(+1,IX=4) Y=ADJ(+1,IY=4): [%c %c]\n",
                   classify_ch(coeffs,4,2,0,in_buf[0],ilv_out,4,N),
                   classify_ch(coeffs,4,2,1,in_buf[1],ilv_out+1,4,N));
        }
        /* Case D: C=2, X reversed adjacent (-1) with IX=2, Y adjacent (+1) with IY=2 */
        for (size_t i = 0; i < N; i++) { ilv_in[i*2+1] = in_buf[0][i]; ilv_in[i*2+0] = in_buf[1][i]; }
        {
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 4, 2);
            const float *ins[2] = {ilv_in+1, ilv_in};
            float *outs[2] = {ilv_out, ilv_out+1};
            vDSP_biquadm(st, ins, 2, outs, 2, N);
            vDSP_biquadm_DestroySetup(st);
            printf("C=2 X=REV(-1,IX=2) Y=ADJ(+1,IY=2): [%c %c]\n",
                   classify_ch(coeffs,4,2,0,in_buf[0],ilv_out,2,N),
                   classify_ch(coeffs,4,2,1,in_buf[1],ilv_out+1,2,N));
        }
        /* Case E: C=2, ILV(2,2) with bs=1 and bs=2 */
        for (size_t i = 0; i < N; i++) for (size_t c = 0; c < 2; c++) ilv_in[i*2+c] = in_buf[c][i];
        for (size_t bs = 1; bs <= 2; bs++) {
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 4, 2);
            for (size_t off = 0; off < N; off += bs) {
                const float *ins[2] = {ilv_in + off*2, ilv_in + off*2 + 1};
                float *outs[2] = {ilv_out + off*2, ilv_out + off*2 + 1};
                vDSP_biquadm(st, ins, 2, outs, 2, bs);
            }
            vDSP_biquadm_DestroySetup(st);
            printf("C=2 ILV(2,2) bs=%zu: [%c %c]\n", bs,
                   classify_ch(coeffs,4,2,0,in_buf[0],ilv_out,2,N),
                   classify_ch(coeffs,4,2,1,in_buf[1],ilv_out+1,2,N));
        }

        /* Case F: C=4, two separate stereo interleaved buffers (IX=2, IY=2) */
        fill_coeffs(coeffs, 4, 4);
        float stA_in[128*2], stB_in[128*2], stA_out[128*2], stB_out[128*2];
        for (size_t i = 0; i < N; i++) {
            stA_in[i*2] = in_buf[0][i]; stA_in[i*2+1] = in_buf[1][i];
            stB_in[i*2] = in_buf[2][i]; stB_in[i*2+1] = in_buf[3][i];
        }
        {
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 4, 4);
            const float *ins[4] = {stA_in, stA_in+1, stB_in, stB_in+1};
            float *outs[4] = {stA_out, stA_out+1, stB_out, stB_out+1};
            vDSP_biquadm(st, ins, 2, outs, 2, N);
            vDSP_biquadm_DestroySetup(st);
            printf("C=4 TWO_STEREO(IX=2,IY=2): [%c %c %c %c]\n",
                   classify_ch(coeffs,4,4,0,in_buf[0],stA_out,2,N),
                   classify_ch(coeffs,4,4,1,in_buf[1],stA_out+1,2,N),
                   classify_ch(coeffs,4,4,2,in_buf[2],stB_out,2,N),
                   classify_ch(coeffs,4,4,3,in_buf[3],stB_out+1,2,N));
        }

        /* Case G: C=4,5,6,7,8 full interleaved (IX=C, IY=C) */
        for (size_t C = 3; C <= 8; C++) {
            fill_coeffs(coeffs, 4, C);
            for (size_t i = 0; i < N; i++)
                for (size_t c = 0; c < C; c++)
                    ilv_in[i * C + c] = in_buf[c][i];
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 4, C);
            const float *ins[8];
            float *outs[8];
            for (size_t c = 0; c < C; c++) { ins[c] = ilv_in + c; outs[c] = ilv_out + c; }
            vDSP_biquadm(st, ins, (vDSP_Stride)C, outs, (vDSP_Stride)C, N);
            vDSP_biquadm_DestroySetup(st);
            printf("C=%zu ILV(%zu,%zu): [", C, C, C);
            for (size_t c = 0; c < C; c++)
                printf("%c%s", classify_ch(coeffs,4,C,c,in_buf[c],ilv_out+c,(vDSP_Stride)C,N), c+1<C?" ":"");
            printf("]\n");
        }
    }

    printf("\n=== 2. SetActiveFilters probe (C=4, S=4, planar) ===\n");
    {
        fill_coeffs(coeffs, 4, 4);
        float out[4][128];
        bool masks[4][4] = {
            {true, true, true, true},
            {true, false, true, true},
            {true, false, false, true},
            {false, false, false, false}
        };
        for (int m = 0; m < 4; m++) {
            vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 4, 4);
            vDSP_biquadm_SetActiveFilters(st, masks[m]);
            const float *ins[4] = {in_buf[0], in_buf[1], in_buf[2], in_buf[3]};
            float *outs[4] = {out[0], out[1], out[2], out[3]};
            vDSP_biquadm(st, ins, 1, outs, 1, N);
            vDSP_biquadm_DestroySetup(st);
            printf("mask={%d,%d,%d,%d}: ", masks[m][0], masks[m][1], masks[m][2], masks[m][3]);
            for (size_t c = 0; c < 4; c++) {
                int eq_in = 0;
                for (size_t i = 0; i < N; i++) if (f2u(out[c][i]) == f2u(in_buf[c][i])) eq_in++;
                if (eq_in == (int)N) printf("ch%zu=BYPASS ", c);
                else printf("ch%zu=%c ", c, classify_ch(coeffs,4,4,c,in_buf[c],out[c],1,N));
            }
            printf("\n");
        }
    }

    printf("\n=== 3. SetCoefficientsSingle vs CreateSetup for C=1 (H/C1/C2 precision check) ===\n");
    {
        fill_coeffs(coeffs, 1, 1);
        float cf[5] = {(float)coeffs[0], (float)coeffs[1], (float)coeffs[2], (float)coeffs[3], (float)coeffs[4]};
        double cd_from_f[5] = {cf[0], cf[1], cf[2], cf[3], cf[4]};
        float o_set_s[128], o_create_f[128], o_create_d[128];

        vDSP_biquadm_Setup st1 = vDSP_biquadm_CreateSetup(coeffs, 1, 1);
        vDSP_biquadm_SetCoefficientsSingle(st1, cf, 0, 0, 1, 1);
        const float *ins[1] = {in_buf[0]};
        float *o1[1] = {o_set_s};
        vDSP_biquadm(st1, ins, 1, o1, 1, N);
        vDSP_biquadm_DestroySetup(st1);

        vDSP_biquadm_Setup st2 = vDSP_biquadm_CreateSetup(cd_from_f, 1, 1);
        float *o2[1] = {o_create_f};
        vDSP_biquadm(st2, ins, 1, o2, 1, N);
        vDSP_biquadm_DestroySetup(st2);

        vDSP_biquadm_Setup st3 = vDSP_biquadm_CreateSetup(coeffs, 1, 1);
        float *o3[1] = {o_create_d};
        vDSP_biquadm(st3, ins, 1, o3, 1, N);
        vDSP_biquadm_DestroySetup(st3);

        int d_sf = 0, d_sd = 0;
        for (size_t i = 0; i < N; i++) {
            if (f2u(o_set_s[i]) != f2u(o_create_f[i])) d_sf++;
            if (f2u(o_set_s[i]) != f2u(o_create_d[i])) d_sd++;
        }
        printf("C=1 SetCoefficientsSingle vs CreateSetup((double)(float)c): %d diffs (vs double c: %d diffs)\n", d_sf, d_sd);
    }

    printf("\n=== 4. SetTargetsSingle / SetTargetsDouble probe ===\n");
    {
        /* Use a simple 1-section pure gain filter [b0, 0, 0, 0, 0] with x[i]=1.0f so y[i] = b0(i) directly! */
        double c_init[10] = { 1.0, 0.0, 0.0, 0.0, 0.0,  1.0, 0.0, 0.0, 0.0, 0.0 };
        double c_targ[10] = { 2.0, 0.0, 0.0, 0.0, 0.0,  2.0, 0.0, 0.0, 0.0, 0.0 };
        float ones[32], out_t[2][32];
        for (int i = 0; i < 32; i++) ones[i] = 1.0f;

        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c_init, 1, 2);
        vDSP_biquadm_SetTargetsDouble(st, c_targ, 0.25f, 0.01f, 0, 0, 1, 2);
        const float *ins[2] = {ones, ones};
        float *outs[2] = {out_t[0], out_t[1]};
        vDSP_biquadm(st, ins, 1, outs, 1, 24);
        vDSP_biquadm_DestroySetup(st);

        printf("b0 ramping from 1.0 -> 2.0 (rate=0.25, thresh=0.01):\n");
        for (int i = 0; i < 24; i++) {
            printf("  i=%2d: y=%.9g (0x%08x)\n", i, out_t[0][i], f2u(out_t[0][i]));
        }
    }

    return 0;
}
