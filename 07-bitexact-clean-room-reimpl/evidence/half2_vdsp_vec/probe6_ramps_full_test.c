#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Candidate 1: cr_vDSP_vgen
static void cr_vDSP_vgen(const float *A, const float *B, float *C, vDSP_Stride IC, vDSP_Length N) {
    if (N == 0) return;
    float start = *A;
    if (N == 1) {
        C[0] = start;
        return;
    }
    float end = *B;
    float step = (end - start) / (float)(N - 1);

    if (IC != 1) {
        // Test scalar loop for stride != 1 first
        float r = start;
        for (vDSP_Length i = 0; i < N; i++) {
            C[i * IC] = r;
            r += step;
        }
        return;
    }

    vDSP_Length idx = 0;
    vDSP_Length rem = N;
    float r = start;

    // Alignment prologue to 16-byte boundary of C (only if N >= threshold? let's test!)
    uintptr_t mis = ((uintptr_t)C) & 15u;
    if (mis != 0 && rem >= 4) { // we'll verify exact threshold!
        vDSP_Length pre = (16u - mis) / 4u;
        if (pre > rem) pre = rem;
        for (vDSP_Length k = 0; k < pre; k++) {
            C[idx++] = r;
            r += step;
        }
        rem -= pre;
    }

    if (rem >= 32) {
        float v[8][4];
        v[0][0] = r;
        v[0][1] = fmaf(1.0f, step, r);
        v[0][2] = fmaf(2.0f, step, r);
        v[0][3] = fmaf(3.0f, step, r);
        float s4 = 4.0f * step;
        float s8 = 8.0f * step;
        float s16 = 16.0f * step;
        float s32 = 32.0f * step;
        for (int j = 0; j < 4; j++) v[1][j] = v[0][j] + s4;
        for (int j = 0; j < 4; j++) v[2][j] = v[0][j] + s8;
        for (int j = 0; j < 4; j++) v[3][j] = v[1][j] + s8;
        for (int k = 0; k < 4; k++)
            for (int j = 0; j < 4; j++)
                v[k + 4][j] = v[k][j] + s16;

        while (rem >= 32) {
            for (int k = 0; k < 8; k++) {
                for (int j = 0; j < 4; j++) {
                    C[idx + k * 4 + j] = v[k][j];
                    v[k][j] += s32;
                }
            }
            idx += 32;
            rem -= 32;
        }
        r = v[0][0];
    }

    if (rem >= 4) {
        float v0[4] = { r, fmaf(1.0f, step, r), fmaf(2.0f, step, r), fmaf(3.0f, step, r) };
        float s4 = 4.0f * step;
        while (rem >= 4) {
            for (int j = 0; j < 4; j++) {
                C[idx + j] = v0[j];
                v0[j] += s4;
            }
            idx += 4;
            rem -= 4;
        }
        r = v0[0];
    }

    while (rem > 0) {
        C[idx++] = r;
        r += step;
        rem--;
    }
}

// Candidate 2: cr_vDSP_vrampmul2
static void cr_vDSP_vrampmul2(const float *I0, const float *I1, vDSP_Stride IS,
                              float *Start, const float *Step,
                              float *O0, float *O1, vDSP_Stride OS, vDSP_Length N) {
    float r = *Start;
    float step = *Step;
    if (N == 0) return;

    if (IS != 1 || OS != 1) {
        for (vDSP_Length i = 0; i < N; i++) {
            O0[i * OS] = I0[i * IS] * r;
            O1[i * OS] = I1[i * IS] * r;
            r += step;
        }
        *Start = r;
        return;
    }

    vDSP_Length idx = 0;
    vDSP_Length rem = N;

    uintptr_t mis = ((uintptr_t)O0) & 15u;
    if (mis != 0 && rem >= 4) {
        vDSP_Length pre = (16u - mis) / 4u;
        if (pre > rem) pre = rem;
        for (vDSP_Length k = 0; k < pre; k++) {
            O0[idx] = I0[idx] * r;
            O1[idx] = I1[idx] * r;
            r += step;
            idx++;
        }
        rem -= pre;
    }

    if (rem >= 32) {
        float v[8][4];
        v[0][0] = r;
        v[0][1] = fmaf(1.0f, step, r);
        v[0][2] = fmaf(2.0f, step, r);
        v[0][3] = fmaf(3.0f, step, r);
        float s4 = 4.0f * step;
        float s32 = 32.0f * step;
        for (int k = 1; k < 8; k++)
            for (int j = 0; j < 4; j++)
                v[k][j] = v[k - 1][j] + s4;

        while (rem >= 32) {
            for (int k = 0; k < 8; k++) {
                for (int j = 0; j < 4; j++) {
                    O0[idx + k * 4 + j] = I0[idx + k * 4 + j] * v[k][j];
                    O1[idx + k * 4 + j] = I1[idx + k * 4 + j] * v[k][j];
                    v[k][j] += s32;
                }
            }
            idx += 32;
            rem -= 32;
        }
        r = v[0][0];
    }

    if (rem >= 4) {
        float v0[4] = { r, fmaf(1.0f, step, r), fmaf(2.0f, step, r), fmaf(3.0f, step, r) };
        float s4 = 4.0f * step;
        while (rem >= 4) {
            for (int j = 0; j < 4; j++) {
                O0[idx + j] = I0[idx + j] * v0[j];
                O1[idx + j] = I1[idx + j] * v0[j];
                v0[j] += s4;
            }
            idx += 4;
            rem -= 4;
        }
        r = v0[0];
    }

    while (rem > 0) {
        O0[idx] = I0[idx] * r;
        O1[idx] = I1[idx] * r;
        r += step;
        idx++;
        rem--;
    }
    *Start = r;
}

// Candidate 3: cr_vDSP_vrampmuladd2
static void cr_vDSP_vrampmuladd2(const float *I0, const float *I1, vDSP_Stride IS,
                                 float *Start, const float *Step,
                                 float *O0, float *O1, vDSP_Stride OS, vDSP_Length N) {
    float r = *Start;
    float step = *Step;
    if (N == 0) return;

    if (IS != 1 || OS != 1) {
        for (vDSP_Length i = 0; i < N; i++) {
            O0[i * OS] = fmaf(I0[i * IS], r, O0[i * OS]);
            O1[i * OS] = fmaf(I1[i * IS], r, O1[i * OS]);
            r += step;
        }
        *Start = r;
        return;
    }

    vDSP_Length idx = 0;
    vDSP_Length rem = N;

    uintptr_t mis0 = ((uintptr_t)O0) & 15u;
    uintptr_t mis1 = ((uintptr_t)O1) & 15u;
    if (mis0 != 0 && mis0 == mis1 && rem >= 4) {
        vDSP_Length pre = (16u - mis0) / 4u;
        if (pre > rem) pre = rem;
        for (vDSP_Length k = 0; k < pre; k++) {
            O0[idx] = fmaf(I0[idx], r, O0[idx]);
            O1[idx] = fmaf(I1[idx], r, O1[idx]);
            r += step;
            idx++;
        }
        rem -= pre;
    }

    if (rem >= 16) {
        float v[4][4];
        v[0][0] = r;
        v[0][1] = fmaf(1.0f, step, r);
        v[0][2] = fmaf(2.0f, step, r);
        v[0][3] = fmaf(3.0f, step, r);
        float s4 = 4.0f * step;
        float s16 = 16.0f * step;
        for (int k = 1; k < 4; k++)
            for (int j = 0; j < 4; j++)
                v[k][j] = v[k - 1][j] + s4;

        while (rem >= 16) {
            for (int k = 0; k < 4; k++) {
                for (int j = 0; j < 4; j++) {
                    O0[idx + k * 4 + j] = I0[idx + k * 4 + j] * v[k][j] + O0[idx + k * 4 + j];
                    O1[idx + k * 4 + j] = I1[idx + k * 4 + j] * v[k][j] + O1[idx + k * 4 + j];
                    v[k][j] += s16;
                }
            }
            idx += 16;
            rem -= 16;
        }
        r = v[0][0];
    }

    if (rem >= 4) {
        float v0[4] = { r, fmaf(1.0f, step, r), fmaf(2.0f, step, r), fmaf(3.0f, step, r) };
        float s4 = 4.0f * step;
        while (rem >= 4) {
            for (int j = 0; j < 4; j++) {
                O0[idx + j] = I0[idx + j] * v0[j] + O0[idx + j];
                O1[idx + j] = I1[idx + j] * v0[j] + O1[idx + j];
                v0[j] += s4;
            }
            idx += 4;
            rem -= 4;
        }
        r = v0[0];
    }

    while (rem > 0) {
        O0[idx] = fmaf(I0[idx], r, O0[idx]);
        O1[idx] = fmaf(I1[idx], r, O1[idx]);
        r += step;
        idx++;
        rem--;
    }
    *Start = r;
}

int main(void) {
    const size_t MAXN = 2048 + 64;
    float *in0 = aligned_alloc(64, MAXN * sizeof(float));
    float *in1 = aligned_alloc(64, MAXN * sizeof(float));
    float *init0 = aligned_alloc(64, MAXN * sizeof(float));
    float *init1 = aligned_alloc(64, MAXN * sizeof(float));
    float *a0 = aligned_alloc(64, MAXN * sizeof(float));
    float *a1 = aligned_alloc(64, MAXN * sizeof(float));
    float *c0 = aligned_alloc(64, MAXN * sizeof(float));
    float *c1 = aligned_alloc(64, MAXN * sizeof(float));

    uint64_t rng = 0x13579bdf2468ace0ULL;
    for (size_t i = 0; i < MAXN; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        in0[i] = u2f(0x3e000000u | (uint32_t)(rng & 0x01ffffffu));
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        in1[i] = u2f(0xbe000000u | (uint32_t)(rng & 0x01ffffffu));
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        init0[i] = u2f(0x3e800000u | (uint32_t)(rng & 0x00ffffffu));
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        init1[i] = u2f(0xbe800000u | (uint32_t)(rng & 0x00ffffffu));
    }

    // Test vDSP_vgen across N=1..150, 256, 512, 1024 and all 4 alignments and stride=1,2
    printf("=== TEST vDSP_vgen ===\n");
    int vgen_diffs = 0;
    float pairs[][2] = { {1.0f, 0.501187265f}, {0.37f, 0.75f}, {-1.234567f, 9.876543f}, {0.0f, 1.0f} };
    for (int st = 1; st <= 2; st++) {
        for (int off = 0; off < 4; off++) {
            for (int pi = 0; pi < 4; pi++) {
                float S = pairs[pi][0], E = pairs[pi][1];
                for (int N = 1; N <= 140; N++) {
                    vDSP_vgen(&S, &E, a0 + off, st, (vDSP_Length)N);
                    cr_vDSP_vgen(&S, &E, c0 + off, st, (vDSP_Length)N);
                    int d = 0, first_i = -1;
                    for (int i = 0; i < N; i++) {
                        if (f2u(a0[off + i*st]) != f2u(c0[off + i*st])) {
                            if (first_i < 0) first_i = i;
                            d++;
                        }
                    }
                    if (d) {
                        if (vgen_diffs < 20)
                            printf("  vgen DIFF st=%d off=%d pi=%d N=%3d: d=%d first_i=%d apple=%08x cr=%08x\n",
                                   st, off, pi, N, d, first_i, f2u(a0[off+first_i*st]), f2u(c0[off+first_i*st]));
                        vgen_diffs++;
                    }
                }
            }
        }
    }
    printf("vDSP_vgen total failing cases: %d\n", vgen_diffs);

    // Test vDSP_vrampmul2 across N=1..140, 256, 512, 1024 and all 4 alignments and stride=1,2
    printf("\n=== TEST vDSP_vrampmul2 ===\n");
    int m2_diffs = 0;
    float rpairs[][2] = {
        {0.0f, u2f(0x395a740d)},
        {1.0f, -u2f(0x395a740d)},
        {0.3712345f, 0.00123456789f},
        {-2.7182818f, 0.031415926f}
    };
    for (int st = 1; st <= 2; st++) {
        for (int off = 0; off < 4; off++) {
            for (int pi = 0; pi < 4; pi++) {
                float S = rpairs[pi][0], B = rpairs[pi][1];
                for (int N = 1; N <= 140; N++) {
                    float sa = S, sc = S;
                    vDSP_vrampmul2(in0+off, in1+off, st, &sa, &B, a0+off, a1+off, st, (vDSP_Length)N);
                    cr_vDSP_vrampmul2(in0+off, in1+off, st, &sc, &B, c0+off, c1+off, st, (vDSP_Length)N);
                    int d = 0, first_i = -1;
                    for (int i = 0; i < N; i++) {
                        if (f2u(a0[off+i*st]) != f2u(c0[off+i*st]) || f2u(a1[off+i*st]) != f2u(c1[off+i*st])) {
                            if (first_i < 0) first_i = i;
                            d++;
                        }
                    }
                    int sd = (f2u(sa) != f2u(sc));
                    if (d || sd) {
                        if (m2_diffs < 20)
                            printf("  vrampmul2 DIFF st=%d off=%d pi=%d N=%3d: d=%d first_i=%d sd=%d (sa=%08x sc=%08x)\n",
                                   st, off, pi, N, d, first_i, sd, f2u(sa), f2u(sc));
                        m2_diffs++;
                    }
                }
            }
        }
    }
    printf("vDSP_vrampmul2 total failing cases: %d\n", m2_diffs);

    // Test vDSP_vrampmuladd2 across N=1..140, all 4 alignments (same and mismatched out0/out1) and stride=1,2
    printf("\n=== TEST vDSP_vrampmuladd2 ===\n");
    int ma2_diffs = 0;
    for (int st = 1; st <= 2; st++) {
        for (int o0 = 0; o0 < 4; o0++) {
            for (int o1 = 0; o1 < 4; o1++) {
                if (st == 2 && o1 != o0) continue;
                for (int pi = 0; pi < 4; pi++) {
                    float S = rpairs[pi][0], B = rpairs[pi][1];
                    for (int N = 1; N <= 100; N++) {
                        memcpy(a0+o0, init0+o0, N*st*4); memcpy(a1+o1, init1+o1, N*st*4);
                        memcpy(c0+o0, init0+o0, N*st*4); memcpy(c1+o1, init1+o1, N*st*4);
                        float sa = S, sc = S;
                        vDSP_vrampmuladd2(in0+o0, in1+o1, st, &sa, &B, a0+o0, a1+o1, st, (vDSP_Length)N);
                        cr_vDSP_vrampmuladd2(in0+o0, in1+o1, st, &sc, &B, c0+o0, c1+o1, st, (vDSP_Length)N);
                        int d = 0, first_i = -1;
                        for (int i = 0; i < N; i++) {
                            if (f2u(a0[o0+i*st]) != f2u(c0[o0+i*st]) || f2u(a1[o1+i*st]) != f2u(c1[o1+i*st])) {
                                if (first_i < 0) first_i = i;
                                d++;
                            }
                        }
                        int sd = (f2u(sa) != f2u(sc));
                        if (d || sd) {
                            if (ma2_diffs < 25)
                                printf("  vrampmuladd2 DIFF st=%d o0=%d o1=%d pi=%d N=%3d: d=%d first_i=%d sd=%d (sa=%08x sc=%08x)\n",
                                       st, o0, o1, pi, N, d, first_i, sd, f2u(sa), f2u(sc));
                            ma2_diffs++;
                        }
                    }
                }
            }
        }
    }
    printf("vDSP_vrampmuladd2 total failing cases: %d\n", ma2_diffs);

    free(in0); free(in1); free(init0); free(init1); free(a0); free(a1); free(c0); free(c1);
    return 0;
}
