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
    // Load system_sounds 08_Tone3.f32 (ch0/ch1 = LF) around blk 188 (frames 96256..96767)
    const char *cap = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff";
    char path[512];
    const size_t N = 613134;
    float *in4 = malloc(N * 4 * 4);
    float *out4 = malloc(N * 4 * 4);
    snprintf(path, sizeof(path), "%s/08_Tone3.f32", cap);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("Cannot open %s\n", path); return 1; }
    fread(in4, 4, N * 4, f); fclose(f);
    snprintf(path, sizeof(path), "%s/09_ControlFreak.f32", cap);
    f = fopen(path, "rb"); fread(out4, 4, N * 4, f); fclose(f);

    // Check blk 188 (frames 96256..96767) using stage09_cfrk's TP_P18_K/TP_P38_K via vDSP_conv!
    // Actually load our TP=1 ref or run directly on blk 187..189
    float k18[12], k38[12], k58[12], k78[12];
    for (int i = 0; i < 12; i++) {
        k18[i] = TP_P18_K[i];
        k38[i] = TP_P38_K[i];
        k58[i] = TP_P38_K[11 - i];
        k78[i] = TP_P18_K[11 - i];
    }
    const float *ks[4] = { k18, k38, k58, k78 };
    const char *pnames[4] = { "p18", "p38", "p58", "p78" };

    // Extract ch0/ch1 for blk 188 with 11 history samples before 96256
    size_t bstart = 188 * 512; // 96256
    float padL[512 + 11], padR[512 + 11];
    for (int i = 0; i < 512 + 11; i++) {
        padL[i] = in4[(bstart - 11 + i) * 4 + 0];
        padR[i] = in4[(bstart - 11 + i) * 4 + 1];
    }
    float pL[4][512], pR[4][512];
    for (int p = 0; p < 4; p++) {
        vDSP_conv(padL, 1, ks[p] + 11, -1, pL[p], 1, 512, 12);
        vDSP_conv(padR, 1, ks[p] + 11, -1, pR[p], 1, 512, 12);
    }

    // Find all frames in blk 188 where peak exceeds LF limiter threshold (~ -0.3 dB -> 0.96605)
    // Wait: LF threshold in AID37 is -0.3 dB? Let's print all frames with pk > 0.85!
    printf("Peaks > 0.85 in blk 188 (frames 96256..96767):\n");
    for (int i = 0; i < 512; i++) {
        float raw = fmaxf(fabsf(padL[11 + i]), fabsf(padR[11 + i]));
        float pk = raw;
        int win_p = -1, win_ch = -1;
        for (int p = 0; p < 4; p++) {
            if (fabsf(pL[p][i]) > pk) { pk = fabsf(pL[p][i]); win_p = p; win_ch = 0; }
            if (fabsf(pR[p][i]) > pk) { pk = fabsf(pR[p][i]); win_p = p; win_ch = 1; }
        }
        if (pk > 0.85f) {
            printf("  fr=%5zu (i=%3d, mod16=%2d): pk=%.9f (0x%08x) raw=%.7f win=%s ch%d\n",
                   bstart + i, i, i % 16, pk, f2u(pk), raw,
                   win_p >= 0 ? pnames[win_p] : "raw", win_ch);
        }
    }
    return 0;
}
