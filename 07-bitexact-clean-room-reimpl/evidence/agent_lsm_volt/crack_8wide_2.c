#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void swap(int *a, int *b) { int t=*a; *a=*b; *b=t; }

int main(void) {
    FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/00_in.f32", "rb");
    float in2[4096*2]; fread(in2, sizeof(float), 4096*2, fi); fclose(fi);
    float x[4096] = {0};
    for (int i = 352; i < 4096; i++) x[i] = in2[(i-352)*2];

    float ref8[4096];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc/lsm_sys_bs8.f32", "rb");
    fread(ref8, 4, 4096, f); fclose(f);

    float b0 = from_bits(0x3f7d9dd7), b1 = from_bits(0xbff9c4c0), b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d), a2 = from_bits(0x3f74a04d);
    double hd[8], C1d[8], C2d[8];
    double z1d=0, z2d=0;
    for (int i=0;i<8;i++) {
        double xi = (i==0)?1.0:0.0;
        double out = (double)b0*xi + z1d;
        z1d = (double)b1*xi - (double)a1*out + z2d;
        z2d = (double)b2*xi - (double)a2*out;
        hd[i] = out;
    }
    C1d[0]=1; C1d[1]=-(double)a1; C2d[0]=0; C2d[1]=1;
    for (int i=2;i<8;i++) {
        C1d[i] = -(double)a1*C1d[i-1] - (double)a2*C1d[i-2];
        C2d[i] = -(double)a1*C2d[i-1] - (double)a2*C2d[i-2];
    }
    float H[8], C1[8], C2[8];
    for (int i=0;i<8;i++) { H[i]=(float)hd[i]; C1[i]=(float)C1d[i]; C2[i]=(float)C2d[i]; }

    // Precompute A[b/8][k-4] for A = {0, 1, 2, 3, 8}
    float Aval[512][4], z1v[512], z2v[512];
    for (int bi=0; bi<512; bi++) {
        int b = bi * 8;
        float z1=0, z2=0;
        if (b >= 8) {
            z1 = fmaf(-a1, ref8[b-1], fmaf(-a2, ref8[b-2], fmaf(b1, x[b-1], b2*x[b-2])));
            z2 = fmaf(-a2, ref8[b-1], b2*x[b-1]);
        }
        z1v[bi] = z1; z2v[bi] = z2;
        for (int k=4; k<8; k++) {
            float acc = H[k]*x[b+0];
            acc = fmaf(H[k-1], x[b+1], acc);
            acc = fmaf(H[k-2], x[b+2], acc);
            acc = fmaf(H[k-3], x[b+3], acc);
            acc = fmaf(C1[k], z1, acc);
            Aval[bi][k-4] = acc;
        }
    }

    // 1) Test all 120 permutations of B = {4, 5, 6, 7, 9} with y = A + B
    printf("=== 1) All 120 permutations of B={4,5,6,7,9}, y = A + B ===\n");
    int perm[5] = {4, 5, 6, 7, 9};
    // Simple Heap's or nested loops
    for (int i0=0; i0<5; i0++)
    for (int i1=0; i1<5; i1++) if (i1!=i0)
    for (int i2=0; i2<5; i2++) if (i2!=i0 && i2!=i1)
    for (int i3=0; i3<5; i3++) if (i3!=i0 && i3!=i1 && i3!=i2) {
        int i4 = 10 - i0 - i1 - i2 - i3;
        int p[5] = {perm[i0], perm[i1], perm[i2], perm[i3], perm[i4]};
        int d[4] = {0};
        for (int bi=0; bi<512; bi++) {
            int b = bi * 8;
            float val[10];
            for (int j=0; j<8; j++) val[j] = x[b+j];
            val[8] = z1v[bi]; val[9] = z2v[bi];
            for (int k=4; k<8; k++) {
                float coef[10];
                for (int j=0; j<8; j++) coef[j] = (j <= k) ? H[k-j] : 0.0f;
                coef[8] = C1[k]; coef[9] = C2[k];
                float B = coef[p[0]] * val[p[0]];
                for (int t=1; t<5; t++) B = fmaf(coef[p[t]], val[p[t]], B);
                float yk = Aval[bi][k-4] + B;
                if (bits(yk) != bits(ref8[b+k])) d[k-4]++;
            }
        }
        int tot = d[0]+d[1]+d[2]+d[3];
        if (tot < 50) {
            printf("  perm [%d,%d,%d,%d,%d]: tot=%d [%d,%d,%d,%d]\n",
                   p[0], p[1], p[2], p[3], p[4], tot, d[0], d[1], d[2], d[3]);
        }
    }

    // 2) Test y = A + fma(C2, z2, H[k-4]*x4) then fma(H[k-5], x5, ...), etc.
    printf("=== 2) Test (A + B_sub) then FMA remaining terms ===\n");
    // Try split point m = 1..4 of {4,5,6,7} in B={...,9} and rest added to (A+B)
    for (int m=0; m<=4; m++) {
        // B has 4..4+m-1 and 9 (in two orders: x first then 9, or 9 first then x)
        for (int s9=0; s9<2; s9++) {
            int d[4] = {0};
            for (int bi=0; bi<512; bi++) {
                int b = bi * 8;
                float z2 = z2v[bi];
                for (int k=4; k<8; k++) {
                    float B = 0.0f;
                    if (s9 == 0) {
                        if (m == 0) B = C2[k] * z2;
                        else {
                            B = ((4 <= k) ? H[k-4] : 0.0f) * x[b+4];
                            for (int j=5; j<4+m; j++)
                                B = fmaf((j <= k) ? H[k-j] : 0.0f, x[b+j], B);
                            B = fmaf(C2[k], z2, B);
                        }
                    } else {
                        B = C2[k] * z2;
                        for (int j=4; j<4+m; j++)
                            B = fmaf((j <= k) ? H[k-j] : 0.0f, x[b+j], B);
                    }
                    float yk = Aval[bi][k-4] + B;
                    for (int j=4+m; j<8; j++)
                        yk = fmaf((j <= k) ? H[k-j] : 0.0f, x[b+j], yk);
                    if (bits(yk) != bits(ref8[b+k])) d[k-4]++;
                }
            }
            printf("  m=%d s9=%d: tot=%d [%d,%d,%d,%d]\n", m, s9, d[0]+d[1]+d[2]+d[3], d[0], d[1], d[2], d[3]);
        }
    }

    // 3) Test A = {0,1,2,3,8} and B = {4,5,6,7,9} with B computed with DIFFERENT binary trees!
    // Wait: what if B is (x4*H + C2*z2) + (x5*H + ...) etc?
    printf("=== 3) Test (A + fma(C2,z2,H4*x4)) + (x5,x6,x7) and 3-way splits ===\n");
    {
        int d[4] = {0};
        for (int bi=0; bi<512; bi++) {
            int b = bi * 8;
            float z2 = z2v[bi];
            for (int k=4; k<8; k++) {
                float h4 = H[k-4];
                float h5 = (k>=5) ? H[k-5] : 0.0f;
                float h6 = (k>=6) ? H[k-6] : 0.0f;
                float h7 = (k>=7) ? H[k-7] : 0.0f;
                // Wait: what if lo4 is {0,1,2,3} + z1, hi4 is {4,5,6,7} + z2, AND
                // inside hi4: C = (h4*x4 + h5*x5) + (h6*x6 + h7*x7) + ...
                float t0 = fmaf(C2[k], z2, h4 * x[b+4]);
                float t1 = fmaf(h6, x[b+6], h5 * x[b+5]);
                float yk = Aval[bi][k-4] + fmaf(h7, x[b+7], t0 + t1);
                if (bits(yk) != bits(ref8[b+k])) d[k-4]++;
            }
        }
        printf("  tree1: [%d,%d,%d,%d]\n", d[0], d[1], d[2], d[3]);
    }
    return 0;
}
