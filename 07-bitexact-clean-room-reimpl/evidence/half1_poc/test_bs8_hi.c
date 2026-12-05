#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    FILE *fp = fopen("pg6_bs8_512.f32", "rb");
    float raw[1024]; fread(raw, sizeof(float), 1024, fp); fclose(fp);
    float ref8[512]; for (int i=0;i<512;i++) ref8[i] = raw[i*2];

    float g1 = from_bits(0x3f004dcf);
    float r = expf(-1.0f / 80.0f);
    float b = 1.0f - r;
    float r2 = r*r, r3 = r2*r, r4 = r2*r2, r5 = r4*r, r6 = r4*r2, r7 = r4*r3;
    float bx = b * g1;

    // First verify lanes 0..3 of bs=8 on blocks 1..39!
    float v0=g1, v1=fmaf(r,v0,g1), v2=fmaf(r,v1,g1), v3=fmaf(r,v2,g1);
    float s[4] = {b*v0, b*v1, b*v2, b*v3};
    int dl[4] = {0};
    for (int blk = 8; blk + 8 <= 320; blk += 8) {
        float t0 = r * ref8[blk - 1];
        if (bits(t0 + s[0]) != bits(ref8[blk+0])) dl[0]++;
        if (bits(fmaf(r,  t0, s[1])) != bits(ref8[blk+1])) dl[1]++;
        if (bits(fmaf(r2, t0, s[2])) != bits(ref8[blk+2])) dl[2]++;
        if (bits(fmaf(r3, t0, s[3])) != bits(ref8[blk+3])) dl[3]++;
    }
    printf("bs=8 lanes 0..3 diffs (out of 39): %d %d %d %d\n", dl[0], dl[1], dl[2], dl[3]);

    // Now scan lanes 4..7 with ALL candidate bases:
    //  Base A: t4 = r * ref8[blk+3]  (i.e. 2x4 NEON using y[3]!)
    //  Base B: t4 = r4 * (r * ref8[blk-1])
    //  Base C: t4 = r * (r3 * (r * ref8[blk-1]))
    //  Base D: t0 = r * ref8[blk-1], with pw = [r4, r5, r6, r7]
    //  Base E: y[4..7] = fmaf([1, r, r2, r3], r * y[3], ...) vs non-fma!
    for (int k = 4; k < 8; k++) {
        printf("=== Lane %d (out of 39) ===\n", k);
        float s_from_y3_nom = (1.0f - powf(r, k - 3)) * g1;
        float s_from_yp_nom = (1.0f - powf(r, k + 1)) * g1;
        float pw_k3 = (k==4)?1.0f : (k==5)?r : (k==6)?r2 : r3;
        float pw_k  = (k==4)?r4   : (k==5)?r5: (k==6)?r6 : r7;
        for (int mode = 0; mode < 6; mode++) {
            float nom = (mode < 3) ? s_from_y3_nom : s_from_yp_nom;
            uint32_t un = bits(nom);
            int best = 999, bdc = 0;
            for (int dc = -25; dc <= 25; dc++) {
                float sk = from_bits(un + dc);
                int d = 0;
                for (int blk = 8; blk + 8 <= 320; blk += 8) {
                    float yp = ref8[blk-1], y3 = ref8[blk+3], yt = ref8[blk+k];
                    float t0 = r * yp, t_y3 = r * y3, t4 = r4 * t0;
                    float pred = 0;
                    if (mode == 0) pred = (k==4) ? (t_y3 + sk) : fmaf(pw_k3, t_y3, sk);
                    else if (mode == 1) pred = fmaf(pw_k3, t_y3, sk);
                    else if (mode == 2) pred = pw_k3 * t_y3 + sk;
                    else if (mode == 3) pred = (k==4) ? (t4 + sk) : fmaf(pw_k3, t4, sk);
                    else if (mode == 4) pred = fmaf(pw_k, t0, sk);
                    else if (mode == 5) pred = pw_k * t0 + sk;
                    if (bits(pred) != bits(yt)) d++;
                }
                if (d < best) { best = d; bdc = dc; }
            }
            const char *mn[6] = {"y3: fma(r^(k-4), r*y3, s)", "y3: fma_all", "y3: nonfma", "t4=r4*t0: fma(r^(k-4),t4,s)", "t0: fma(r^k, t0, s)", "t0: nonfma"};
            if (best <= 5) printf("  %-28s: best=%2d/39 at dc=%+d (%#x)\n", mn[mode], best, bdc, un + bdc);
        }
    }
    return 0;
}
