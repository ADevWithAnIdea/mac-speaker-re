#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Exact LF lim_only TP=1 runner (copied cleanly from stage09_cfrk.c for blk-level tap testing)
// Wait: let's just load stage09's exact TP_P18_K / TP_P38_K and test +/-1..2 ULP on system_sounds, speech, stepped_pink!
// Actually, check BOTH LF FULL STOCK on system_sounds (106 diffs, ALL in blk 188!) AND speech (2005 diffs) AND stepped_pink (148 diffs)!

static const float TP_P18_0[12] = {
    -0.0089850520f,  0.0161201730f, -0.0288049400f,  0.0515317510f,
    -0.1107269770f,  1.0523042679f,  0.1486490970f, -0.0643485110f,
     0.0359400550f, -0.0212733970f,  0.0118919110f,  0.0018498190f
};
static const float TP_P38_0[12] = {
    -0.0204806120f,  0.0358079229f, -0.0630272933f,  0.1099342965f,
    -0.2168296041f,  0.8440631978f,  0.5034253087f, -0.1802288757f,
     0.0964567931f, -0.0560242219f,  0.0317118381f, -0.0315797272f
};

int main(void) {
    // Check hex of TP_P18_0 and TP_P38_0
    printf("TP_P18_0 hex:\n");
    for (int i = 0; i < 12; i++) printf("  [%2d] = %+.10f (0x%08x)\n", i, TP_P18_0[i], f2u(TP_P18_0[i]));
    printf("TP_P38_0 hex:\n");
    for (int i = 0; i < 12; i++) printf("  [%2d] = %+.10f (0x%08x)\n", i, TP_P38_0[i], f2u(TP_P38_0[i]));

    // Check what pk is needed at fr=96418 (i=162) and fr=96501 (i=245) in blk 188!
    // Load system_sounds 08_Tone3 and 09_ControlFreak
    const char *cap = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff";
    char path[512];
    const size_t N = 613134;
    float *in4 = malloc(N * 4 * 4);
    float *out4 = malloc(N * 4 * 4);
    snprintf(path, sizeof(path), "%s/08_Tone3.f32", cap);
    FILE *f = fopen(path, "rb"); fread(in4, 4, N * 4, f); fclose(f);
    snprintf(path, sizeof(path), "%s/09_ControlFreak.f32", cap);
    f = fopen(path, "rb"); fread(out4, 4, N * 4, f); fclose(f);

    // Check out4[fr] / sat_out[fr - 24] at plateau of peak 1 (fr=96442..96490) and peak 2 (fr=96525..96573)!
    // Wait: on blk 188, LF saturator is ACTIVE (flav=1), so let's print sat_out vs raw in4!
    // At peak 1: raw |x| ~ 0.75, sat(0.75) != 0.75!
    // Let's just run exact LF sat on blk 188 (S_det = 10^(-5/20) = 0.56234187 since LF has no 7-13k energy!)
    // Actually check in Python with Stage09ControlFreak(enable_sat=True, enable_limiter=False) to get exact sat_out!
    return 0;
}
