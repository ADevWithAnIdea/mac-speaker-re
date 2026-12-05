#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static const float TP_P18_K[12] = {
    -0.0089850520f,  0.0161201730f, -0.0288049400f,  0.0515317510f,
    -0.1107269770f,  1.0523042679f,  0.1486490970f, -0.0643485110f,
     0.0359400550f, -0.0212733970f,  0.0118919110f,  0.0018498190f
};
static const float TP_P38_K[12] = {
    -0.0204806120f,  0.0358079229f, -0.0630272933f,  0.1099342965f,
    -0.2168296041f,  0.8440631978f,  0.5034253087f, -0.1802288757f,
     0.0964567931f, -0.0560242219f,  0.0317118381f, -0.0315797272f
};

int main(void) {
    const char *cap = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff";
    char path[512];
    const size_t N = 613134;
    float *in4 = malloc(N * 4 * 4);
    float *out4 = malloc(N * 4 * 4);
    snprintf(path, sizeof(path), "%s/08_Tone3.f32", cap);
    FILE *f = fopen(path, "rb"); fread(in4, 4, N * 4, f); fclose(f);
    snprintf(path, sizeof(path), "%s/09_ControlFreak.f32", cap);
    f = fopen(path, "rb"); fread(out4, 4, N * 4, f); fclose(f);

    // Note: in FULL STOCK LF, input goes through saturator FIRST!
    // Check what LF sat does on blk 188 (frames 96256..96767):
    // Wait: let's inspect raw in4 and out4 ratio on frames 96380..96620!
    // Remember limiter has 24-sample delay: out[fr] = sat_out[fr - 24] * g_sm[fr]!
    size_t bstart = 188 * 512; // 96256
    float padL[512 + 11], padR[512 + 11];
    for (int i = 0; i < 512 + 11; i++) {
        padL[i] = in4[(bstart - 11 + i) * 4 + 0];
        padR[i] = in4[(bstart - 11 + i) * 4 + 1];
    }
    float k18[12], k38[12], k58[12], k78[12];
    for (int i = 0; i < 12; i++) {
        k18[i] = TP_P18_K[i]; k38[i] = TP_P38_K[i];
        k58[i] = TP_P38_K[11 - i]; k78[i] = TP_P18_K[11 - i];
    }
    const float *ks[4] = { k18, k38, k58, k78 };
    const char *pnames[4] = { "p18", "p38", "p58", "p78" };
    float pL[4][512], pR[4][512];
    for (int p = 0; p < 4; p++) {
        vDSP_conv(padL, 1, ks[p] + 11, -1, pL[p], 1, 512, 12);
        vDSP_conv(padR, 1, ks[p] + 11, -1, pR[p], 1, 512, 12);
    }

    // Print peaks > 0.35 in blk 188 around i = 100..400 (frames 96356..96656)
    printf("Peaks > 0.30 in blk 188 (i=100..400, frames 96356..96656):\n");
    for (int i = 100; i < 400; i++) {
        float raw = fmaxf(fabsf(padL[11 + i]), fabsf(padR[11 + i]));
        float pk = raw; int wp = -1, wc = -1;
        for (int p = 0; p < 4; p++) {
            if (fabsf(pL[p][i]) > pk) { pk = fabsf(pL[p][i]); wp = p; wc = 0; }
            if (fabsf(pR[p][i]) > pk) { pk = fabsf(pR[p][i]); wp = p; wc = 1; }
        }
        if (pk > 0.30f) {
            printf("  fr=%5zu (i=%3d, mod16=%2d): pk=%.9f (0x%08x) raw=%.7f win=%s ch%d | p18=%.7f p38=%.7f p58=%.7f p78=%.7f\n",
                   bstart + i, i, i % 16, pk, f2u(pk), raw,
                   wp >= 0 ? pnames[wp] : "raw", wc,
                   wc==0?pL[0][i]:pR[0][i], wc==0?pL[1][i]:pR[1][i],
                   wc==0?pL[2][i]:pR[2][i], wc==0?pL[3][i]:pR[3][i]);
        }
    }
    return 0;
}
