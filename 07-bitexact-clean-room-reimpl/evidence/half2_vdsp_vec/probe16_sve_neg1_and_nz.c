#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void cr_vDSP_sve(const float *A, vDSP_Stride IA, float *C, vDSP_Length N) {
    if (N == 0) { *C = 0.0f; return; }
    if (IA == -1) {
        A = A - (ptrdiff_t)(N - 1);
        IA = 1;
    }

    if (IA != 1) {
        if (N == 1) { *C = 0.0f + A[0]; return; }
        if (N == 2) { *C = (0.0f + A[0]) + (0.0f + A[IA]); return; }
        if (N == 3) { *C = ((0.0f + A[0]) + A[2 * IA]) + (0.0f + A[IA]); return; }
        float v[4] = { A[0], A[IA], A[2 * IA], A[3 * IA] };
        vDSP_Length i = 4;
        while (i + 4 <= N) {
            v[0] += A[(vDSP_Stride)(i + 0) * IA];
            v[1] += A[(vDSP_Stride)(i + 1) * IA];
            v[2] += A[(vDSP_Stride)(i + 2) * IA];
            v[3] += A[(vDSP_Stride)(i + 3) * IA];
            i += 4;
        }
        float s = (v[0] + v[1]) + (v[2] + v[3]);
        while (i < N) {
            s += A[(vDSP_Stride)i * IA];
            i++;
        }
        *C = s;
        return;
    }

    float v0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    vDSP_Length i = 0;

    if (N >= 32) {
        float a[16];
        for (int k = 0; k < 16; k++) a[k] = A[k] + A[16 + k];
        i = 32;
        if (N >= 128) {
            float b[16];
            for (int k = 0; k < 16; k++) {
                a[k] += A[i + k];
                b[k] = A[i + 16 + k];
            }
            i += 32;
            while (N - i >= 64) {
                for (int k = 0; k < 16; k++) {
                    a[k] += A[i + k];
                    b[k] += A[i + 16 + k];
                }
                i += 32;
            }
            for (int k = 0; k < 16; k++) a[k] += b[k];
        }
        while (N - i >= 32) {
            for (int k = 0; k < 16; k++) a[k] += A[i + k];
            for (int k = 0; k < 16; k++) a[k] += A[i + 16 + k];
            i += 32;
        }
        float v1[4];
        for (int j = 0; j < 4; j++) {
            v0[j] = a[j] + a[8 + j];
            v1[j] = a[4 + j] + a[12 + j];
        }
        for (int j = 0; j < 4; j++) v0[j] += v1[j];
    } else if (N >= 16) {
        float v1[4];
        for (int j = 0; j < 4; j++) {
            v0[j] = A[j] + A[8 + j];
            v1[j] = A[4 + j] + A[12 + j];
        }
        i = 16;
        if (N - i >= 8) {
            for (int j = 0; j < 4; j++) {
                v0[j] += A[i + j];
                v1[j] += A[i + 4 + j];
            }
            i += 8;
        }
        for (int j = 0; j < 4; j++) v0[j] += v1[j];
    } else if (N >= 8) {
        for (int j = 0; j < 4; j++) v0[j] = A[j] + A[4 + j];
        i = 8;
    } else if (N >= 4) {
        for (int j = 0; j < 4; j++) v0[j] = A[j];
        i = 4;
    }

    while (N - i >= 4) {
        for (int j = 0; j < 4; j++) v0[j] += A[i + j];
        i += 4;
    }
    if (N - i >= 2) {
        v0[0] += A[i];
        v0[1] += A[i + 1];
        v0[2] += 0.0f;
        v0[3] += 0.0f;
        i += 2;
    }
    if (i < N) {
        v0[0] += A[i];
        v0[1] += 0.0f;
        v0[2] += 0.0f;
        v0[3] += 0.0f;
    }
    *C = (v0[0] + v0[1]) + (v0[2] + v0[3]);
}

int main(void) {
    float *buf = aligned_alloc(64, 4096 * sizeof(float));
    float *nz = aligned_alloc(64, 4096 * sizeof(float));
    uint64_t rng = 0x55aa1234deadbeefULL;
    for (int i = 0; i < 4096; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        uint32_t u = (uint32_t)(rng >> 32);
        u = (u & 0x807fffffu) | ((120u + ((u >> 23) & 15u)) << 23);
        buf[i] = u2f(u);
        nz[i] = -0.0f;
    }

    int st_list[] = {1, -1, 2, -2, 3};
    for (int si = 0; si < 5; si++) {
        vDSP_Stride st = st_list[si];
        int dr = 0, dnz = 0;
        for (int N = 0; N <= 300; N++) {
            const float *p = (st < 0) ? (buf + 2000) : buf;
            const float *pnz = (st < 0) ? (nz + 2000) : nz;
            float oa = 0, oc = 0;
            vDSP_sve(p, st, &oa, (vDSP_Length)N);
            cr_vDSP_sve(p, st, &oc, (vDSP_Length)N);
            if (f2u(oa) != f2u(oc)) {
                if (dr < 5) printf("  rand DIFF st=%ld N=%d: apple=%08x cr=%08x\n", (long)st, N, f2u(oa), f2u(oc));
                dr++;
            }
            vDSP_sve(pnz, st, &oa, (vDSP_Length)N);
            cr_vDSP_sve(pnz, st, &oc, (vDSP_Length)N);
            if (f2u(oa) != f2u(oc)) {
                if (dnz < 5) printf("  -0.0 DIFF st=%ld N=%d: apple=%08x cr=%08x\n", (long)st, N, f2u(oa), f2u(oc));
                dnz++;
            }
        }
        printf("st=%+ld: rand_diffs=%d nz_diffs=%d\n", (long)st, dr, dnz);
    }

    free(buf); free(nz);
    return 0;
}
