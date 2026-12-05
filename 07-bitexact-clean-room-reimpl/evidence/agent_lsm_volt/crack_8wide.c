#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Terms for lane k (4..7):
// 0..7: H[k-j] * x[b+j] (0 if j > k)
// 8: C1[k] * z1
// 9: C2[k] * z2
static float eval_chain(const int *idx, int len, const float *coef, const float *val) {
    if (len == 0) return 0.0f;
    float acc = coef[idx[0]] * val[idx[0]];
    for (int i = 1; i < len; i++) {
        acc = fmaf(coef[idx[i]], val[idx[i]], acc);
    }
    return acc;
}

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

    // First test lanes 0..3 using ref8's own y[6], y[7] for z1, z2 update!
    {
        int lo_diffs[4] = {0};
        for (int b=0; b<4096; b+=8) {
            float z1=0, z2=0;
            if (b >= 8) {
                z1 = fmaf(-a1, ref8[b-1], fmaf(-a2, ref8[b-2], fmaf(b1, x[b-1], b2*x[b-2])));
                z2 = fmaf(-a2, ref8[b-1], b2*x[b-1]);
            }
            for (int k=0; k<4; k++) {
                float acc = H[k]*x[b];
                for (int j=1; j<=k; j++) acc = fmaf(H[k-j], x[b+j], acc);
                acc = fmaf(C1[k], z1, acc);
                acc = fmaf(C2[k], z2, acc);
                if (bits(acc) != bits(ref8[b+k])) lo_diffs[k]++;
            }
        }
        printf("Lanes 0..3 (ord=2, teacher-forced z1/z2) diffs: [%d, %d, %d, %d]\n",
               lo_diffs[0], lo_diffs[1], lo_diffs[2], lo_diffs[3]);
    }

    // Test candidate 2-chain splits for lanes 4..7 (teacher-forced first, then full closed-loop!)
    typedef struct {
        const char *name;
        int nA, A[10];
        int nB, B[10];
    } Split;

    Split splits[] = {
        // Even / odd (x first, state last)
        {"even_odd_x_first",     5, {0,2,4,6,8}, 5, {1,3,5,7,9}},
        {"even_odd_x_first_sw",  5, {0,2,4,6,9}, 5, {1,3,5,7,8}},
        // Even / odd (state first, x after)
        {"even_odd_s_first",     5, {8,0,2,4,6}, 5, {9,1,3,5,7}},
        {"even_odd_s_first_sw",  5, {9,0,2,4,6}, 5, {8,1,3,5,7}},
        // Lo4 / Hi4 (x first, state last)
        {"lo4_hi4_x_first",      5, {0,1,2,3,8}, 5, {4,5,6,7,9}},
        {"lo4_hi4_x_first_sw",   5, {0,1,2,3,9}, 5, {4,5,6,7,8}},
        // Lo4 / Hi4 (state first)
        {"lo4_hi4_s_first",      5, {8,0,1,2,3}, 5, {9,4,5,6,7}},
        {"lo4_hi4_s_first_sw",   5, {9,0,1,2,3}, 5, {8,4,5,6,7}},
        // Lo4 + stateA / Hi4 + stateB with reverse x
        {"lo4_hi4_rev",          5, {3,2,1,0,8}, 5, {7,6,5,4,9}},
        {"even_odd_rev",         5, {6,4,2,0,8}, 5, {7,5,3,1,9}},
        {"even_odd_s_rev",       5, {8,6,4,2,0}, 5, {9,7,5,3,1}},
        // 0..3+z1+z2? Wait if z1,z2 in same chain then x=0 would be FMA, not add!
        // What about {0,1,2,3,4,8} vs {5,6,7,9}?
        {"01234z1_567z2",        6, {0,1,2,3,4,8}, 4, {5,6,7,9}},
        {"01234567z1_z2",        9, {0,1,2,3,4,5,6,7,8}, 1, {9}},
        {"01234567z2_z1",        9, {0,1,2,3,4,5,6,7,9}, 1, {8}},
        // Pairwise/stride-2 variants with x0..3 then x4..7
        {"0145z1_2367z2",        5, {0,1,4,5,8}, 5, {2,3,6,7,9}},
        {"0145z2_2367z1",        5, {0,1,4,5,9}, 5, {2,3,6,7,8}},
        {"z1_0145_z2_2367",      5, {8,0,1,4,5}, 5, {9,2,3,6,7}},
        // State in middle: x0..3, z1, x4..7? No, separate chains
        // What about {0,1,2,3} + {4,5,6,7} with z1/z2 before/after? Already covered above.
        // What about 0,2,4,6 + 8 vs 1,3,5,7 + 9 but skipping zeros when j>k?
        // Wait: in eval_chain, if coef=0, fma(0, val, acc) = acc, UNLESS idx[0] has coef=0!
        // For k=4: j=5,6,7 have coef=0. In lo4_hi4: B starts at 4 (coef=H[0]!=0).
        // In even_odd: A starts at 0 (coef!=0), B starts at 1 (coef!=0).
        // What about {8,0,1,2,3} vs {9,4,5,6,7} (already there)
        // What about {0,4,1,5,8} vs {2,6,3,7,9}?
        {"0415z1_2637z2",        5, {0,4,1,5,8}, 5, {2,6,3,7,9}},
        // What about {0,1,8} vs {2,3,4,5,6,7,9}?
        {"01z1_234567z2",        3, {0,1,8}, 7, {2,3,4,5,6,7,9}},
        // What about {4,5,6,7} in one and {0,1,2,3} in other, z1 on hi4? Already lo4_hi4_x_first_sw.
    };
    int nsplits = sizeof(splits)/sizeof(splits[0]);

    for (int s = 0; s < nsplits; s++) {
        int hi_diffs[4] = {0};
        for (int b=0; b<4096; b+=8) {
            float z1=0, z2=0;
            if (b >= 8) {
                z1 = fmaf(-a1, ref8[b-1], fmaf(-a2, ref8[b-2], fmaf(b1, x[b-1], b2*x[b-2])));
                z2 = fmaf(-a2, ref8[b-1], b2*x[b-1]);
            }
            float val[10];
            for (int j=0; j<8; j++) val[j] = x[b+j];
            val[8] = z1; val[9] = z2;
            for (int k=4; k<8; k++) {
                float coef[10];
                for (int j=0; j<8; j++) coef[j] = (j <= k) ? H[k-j] : 0.0f;
                coef[8] = C1[k]; coef[9] = C2[k];
                float a = eval_chain(splits[s].A, splits[s].nA, coef, val);
                float bb = eval_chain(splits[s].B, splits[s].nB, coef, val);
                float yk = a + bb;
                if (bits(yk) != bits(ref8[b+k])) hi_diffs[k-4]++;
            }
        }
        int tot = hi_diffs[0]+hi_diffs[1]+hi_diffs[2]+hi_diffs[3];
        printf("%-22s: tot=%4d  lanes 4..7 = [%d, %d, %d, %d]\n",
               splits[s].name, tot, hi_diffs[0], hi_diffs[1], hi_diffs[2], hi_diffs[3]);
    }

    return 0;
}
