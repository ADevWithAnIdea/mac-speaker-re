#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static float *load_f32(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = malloc((size_t)sz); fread(p, 1, (size_t)sz, f); fclose(f);
    *out_n = (size_t)sz / 4;
    return p;
}

int main(void) {
    /* Load system_sounds 08_Tone3.f32 and oracle ref for blk 185..192! */
    /* First we check pk at f=96418 (ch1, f%512=162) and f=96501 (ch0, f%512=245)! */
    size_t n4 = 0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    size_t nf = n4 / 4;
    float *xL = malloc(nf*4), *xR = malloc(nf*4);
    for (size_t i=0;i<nf;i++) { xL[i] = in4[4*i+0]; xR[i] = in4[4*i+1]; }

    /* Compare P18_old and P18_ols across P = 12..20, lz = 0..P-12 on blk 188! */
    float p18_sets[2][12] = {
        { -0.008985052f, 0.016120173f, -0.028804940f, 0.051531751f,
          -0.110726977f, 1.052304268f,  0.148649097f, -0.064348511f,
           0.035940055f,-0.021273397f,  0.011891911f,  0.001849819f },
        { u2f(0xbc1335de), u2f(0x3c840e50), u2f(0xbcebf82b), u2f(0x3d5312e9),
          u2f(0xbde2c4e5), u2f(0x3f86b1e8), u2f(0x3e18377f), u2f(0xbd83c932),
          u2f(0x3d1335e6), u2f(0xbcae4566), u2f(0x3c42d65d), u2f(0x3af277fe) }
    };
    /* Target pk_or at f=96418 (ch1, blk188 loc=162): 0x3f512352 (0.8169451995)
     * Target pk_or at f=96501 (ch0, blk188 loc=245): 0x3f50f880 (0.8162917863) */
    size_t b188 = 188 * 512;
    printf("Targets: f96418=0x3f512352 (0.8169451995) | f96501=0x3f50f880 (0.8162917863)\n");
    for (int si = 0; si < 2; si++) {
        printf("\n=== P18 set %d (%s) ===\n", si, si ? "OLS" : "old");
        for (int P = 12; P <= 18; P++) {
          for (int lz = 0; lz <= P - 12; lz++) {
            float Hp[32] = {0};
            for (int m=0;m<12;m++) Hp[lz+m] = p18_sets[si][m];
            /* ch1 at loc=162 */
            float padR[600], padL[600], outR[512], outL[512];
            /* Causal conv: out[i] = sum_{m=0..P-1} Hp[m] * x[b188 + i - (m - lz)]
             * Wait: in stage09, pad[P-1 + i] = x[b188 + i + lz] so that m=lz+k reads x[b188+i-k]! */
            for (int j = 0; j < 512 + P - 1; j++) {
                int idx = (int)b188 + j - (P - 1) + lz;
                padL[j] = xL[idx]; padR[j] = xR[idx];
            }
            vDSP_conv(padR, 1, Hp + P - 1, -1, outR, 1, 512, (vDSP_Length)P);
            vDSP_conv(padL, 1, Hp + P - 1, -1, outL, 1, 512, (vDSP_Length)P);
            float pk1 = fabsf(outR[162]), pk2 = fabsf(outL[245]);
            int d1 = (int)f2u(pk1) - (int)0x3f512352u;
            int d2 = (int)f2u(pk2) - (int)0x3f50f880u;
            if (abs(d1) <= 2 && abs(d2) <= 2) {
                printf("  P=%2d lz=%d: f96418=%08x(%+d) f96501=%08x(%+d)\n", P, lz, f2u(pk1), d1, f2u(pk2), d2);
            }
          }
        }
    }
    return 0;
}
