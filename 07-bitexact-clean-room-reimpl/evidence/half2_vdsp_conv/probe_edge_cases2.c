#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static uint32_t rng_state = 0x11223344u;
static float randf(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return ((float)(int32_t)rng_state) * (1.0f / 2147483648.0f);
}

int main(void) {
    float *A = aligned_alloc(64, 16384 * sizeof(float));
    float *F = aligned_alloc(64, 16384 * sizeof(float));
    float *C = aligned_alloc(64, 16384 * sizeof(float));
    for (int i = 0; i < 16384; i++) { A[i] = randf(); F[i] = randf(); }

    printf("=== 1. vDSP_conv non-unit strides (with REAL random data!) ===\n");
    int stride_cases[][3] = {
        {2, 1, 1}, {1, 2, 1}, {1, 1, 2}, {2, -1, 1}, {1, -2, 1},
        {-1, 1, 1}, {1, 1, -1}, {-1, -1, -1}, {3, 2, 4}
    };
    for (int sc = 0; sc < 9; sc++) {
        int IA = stride_cases[sc][0], IF = stride_cases[sc][1], IC = stride_cases[sc][2];
        int N = 35, P = 24;
        float *Ap = A + 4096, *Fp = F + 4096, *Cp = C + 4096;
        vDSP_conv(Ap, IA, Fp, IF, Cp, IC, N, P);
        float A_pack[128], F_pack[64], C_unit[64];
        for (int i = 0; i < N + P; i++) A_pack[i] = Ap[i * IA];
        for (int p = 0; p < P; p++) F_pack[p] = Fp[p * IF];
        vDSP_conv(A_pack, 1, F_pack, 1, C_unit, 1, N, P);
        int diff_unit = 0, diff_scalar = 0, diff_dotpr = 0;
        for (int n = 0; n < N; n++) {
            float got = Cp[n * IC];
            if (f2u(got) != f2u(C_unit[n])) diff_unit++;
            float sf = 0.0f;
            for (int p = 0; p < P; p++) sf = fmaf(Ap[(n + p) * IA], Fp[p * IF], sf);
            if (f2u(got) != f2u(sf)) diff_scalar++;
            float sd = 0.0f;
            vDSP_dotpr(Ap + n * IA, IA, Fp, IF, &sd, P);
            if (f2u(got) != f2u(sd)) diff_dotpr++;
        }
        printf("conv(%+d,%+d,%+d) N=35 P=24: diff_unit=%2d, diff_scalar=%2d, diff_dotpr=%2d\n",
               IA, IF, IC, diff_unit, diff_scalar, diff_dotpr);
    }

    printf("\n=== 2. Check vDSP_dotpr(-1,-1) for N=4..512 ===\n");
    int dmm = 0;
    for (int N = 4; N <= 512; N++) {
        float r1 = 0, r2 = 0;
        vDSP_dotpr(A + N - 1, -1, F + N - 1, -1, &r1, N);
        vDSP_dotpr(A, 1, F, 1, &r2, N);
        if (f2u(r1) != f2u(r2)) dmm++;
    }
    printf("dotpr(-1,-1) vs forward dotpr(+1,+1) diffs (N=4..512): %d\n", dmm);

    printf("\n=== 3. Check vDSP_dotpr(-1, 1) exact 32->4 reduction tree ===\n");
    float M = 16777216.0f, s = 0.25f;
    {
        int N = 32;
        printf("dotpr(-1,1) N=32 cancels-first pairs (all 30 others):\n ");
        for (int a = 0; a < 32; a++) {
            for (int b = a + 1; b < 32; b++) {
                int all_c = 1;
                for (int c = 0; c < 32; c++) {
                    if (c == a || c == b) continue;
                    memset(A, 0, 64 * sizeof(float));
                    for (int k = 0; k < 32; k++) F[k] = 1.0f;
                    A[31 - a] = M; A[31 - b] = -M; A[31 - c] = s;
                    float out = 0;
                    vDSP_dotpr(A + 31, -1, F, 1, &out, 32);
                    if (out != s) { all_c = 0; break; }
                }
                if (all_c) printf(" (%d,%d)", a, b);
            }
        }
        printf("\n");
        printf("dotpr(-1,1) N=32 lane 0 cancels with b before how many others:\n");
        for (int b = 1; b < 32; b++) {
            int cnt = 0;
            for (int c = 1; c < 32; c++) {
                if (c == b) continue;
                memset(A, 0, 64 * sizeof(float));
                for (int k = 0; k < 32; k++) F[k] = 1.0f;
                A[31 - 0] = M; A[31 - b] = -M; A[31 - c] = s;
                float out = 0;
                vDSP_dotpr(A + 31, -1, F, 1, &out, 32);
                if (out == s) cnt++;
            }
            if (cnt > 0) printf("  (0,%2d): %d/30\n", b, cnt);
        }
    }

    printf("\n=== 4. Check vDSP_conv for P=4096, N=4096 (FFT threshold check) ===\n");
    // Just compare C[0] and C[4] with 16-block
    {
        float *Ab = aligned_alloc(64, 16384 * sizeof(float));
        float *Fb = aligned_alloc(64, 8192 * sizeof(float));
        float *Cb = aligned_alloc(64, 8192 * sizeof(float));
        for (int i = 0; i < 16384; i++) Ab[i] = randf();
        for (int i = 0; i < 8192; i++) Fb[i] = randf();
        // Quick FMA probe at P=256, 512, 1024, 2048, 4096, N=4096:
        // If direct conv_block16 is used, C[0] at P with A[0]=-1, F[0]=qv, A[3]=pv, F[3]=pv is 2^-46!
        float pv = 1.0f + ldexpf(1.0f, -23);
        float qv = 1.0f + ldexpf(1.0f, -22);
        int bigPs[] = {256, 512, 1024, 2048, 4096};
        for (int i = 0; i < 5; i++) {
            int P = bigPs[i], N = 4096;
            memset(Ab, 0, (N + P) * sizeof(float));
            memset(Fb, 0, P * sizeof(float));
            Ab[0] = -1.0f; Fb[0] = qv;
            Ab[3] = pv;    Fb[3] = pv;
            vDSP_conv(Ab, 1, Fb, 1, Cb, 1, N, P);
            printf("  N=%d P=%d: C[0]=%08x (expected 2^-46=%08x -> %s)\n",
                   N, P, f2u(Cb[0]), f2u(ldexpf(1.0f, -46)),
                   f2u(Cb[0]) == f2u(ldexpf(1.0f, -46)) ? "DIRECT" : "OTHER!");
        }
        free(Ab); free(Fb); free(Cb);
    }

    free(A); free(F); free(C);
    return 0;
}
