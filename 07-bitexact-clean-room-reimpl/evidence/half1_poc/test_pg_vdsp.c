#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static void cmp(const char *name, const float *ref, const float *pred, size_t n) {
    size_t diffs = 0; uint32_t max_ulp = 0; double max_abs = 0;
    size_t first = (size_t)-1;
    for (size_t i = 0; i < n; i++) {
        uint32_t a = bits(ref[i]), b = bits(pred[i]);
        if (a != b) {
            diffs++;
            if (first == (size_t)-1) first = i;
            double d = fabs((double)ref[i] - (double)pred[i]);
            if (d > max_abs) max_abs = d;
            if ((a>>31)==(b>>31)) { uint32_t u = a>b?a-b:b-a; if (u>max_ulp) max_ulp=u; }
        }
    }
    printf("%-36s: diffs=%4zu/%zu max_ulp=%4u max_abs=%.3e first=%zu\n", name, diffs, n, max_ulp, max_abs, first);
}

int main(void) {
    // Load PreGain=-6.0 output from universal_host (run via python first or file)
    FILE *fp = fopen("volt_pg6.f32", "rb");
    float raw[2048]; fread(raw, sizeof(float), 2048, fp); fclose(fp);
    float ref[1024]; for (int i = 0; i < 1024; i++) ref[i] = raw[i*2];

    float g0 = 1.0f, g1 = (float)pow(10.0, -6.0 / 20.0);
    float ramp[1024];
    vDSP_vgen(&g0, &g1, ramp, 1, 512);
    for (int i = 512; i < 1024; i++) ramp[i] = g1;

    double rd = exp(-1.0 / 80.0);
    float rf = expf(-1.0f / 80.0f);

    // 1. vDSP_deq22 (in two 512-sample blocks!)
    for (int mode = 0; mode < 2; mode++) {
        float bf = mode == 0 ? (float)(1.0 - rd) : (1.0f - rf);
        float a1 = mode == 0 ? (float)(-rd) : (-rf);
        float f[5] = { bf, 0, 0, a1, 0 };
        float x[514], y[514], out[1024];
        x[0] = x[1] = 1.0f; y[0] = y[1] = 1.0f;
        memcpy(x + 2, ramp, 512 * sizeof(float));
        vDSP_deq22(x, 1, f, y, 1, 512);
        memcpy(out, y + 2, 512 * sizeof(float));
        x[0] = x[512]; x[1] = x[513]; y[0] = y[512]; y[1] = y[513];
        memcpy(x + 2, ramp + 512, 512 * sizeof(float));
        vDSP_deq22(x, 1, f, y, 1, 512);
        memcpy(out + 512, y + 2, 512 * sizeof(float));
        cmp(mode == 0 ? "vDSP_deq22 (f64->f32 coeffs)" : "vDSP_deq22 (f32 coeffs)", ref, out, 1024);
    }

    // 2. vDSP_biquad (in two 512-sample blocks!)
    for (int mode = 0; mode < 2; mode++) {
        double c[5] = { mode==0 ? (1.0 - rd) : (double)(1.0f - rf), 0, 0, mode==0 ? -rd : (double)(-rf), 0 };
        vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(c, 1);
        float delay[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float out[1024];
        vDSP_biquad(s, delay, ramp, 1, out, 1, 512);
        vDSP_biquad(s, delay, ramp + 512, 1, out + 512, 1, 512);
        cmp(mode == 0 ? "vDSP_biquad (f64 coeffs)" : "vDSP_biquad (f32 coeffs)", ref, out, 1024);
        vDSP_biquad_DestroySetup(s);
    }

    // 3. Also print first 10 diffs for vDSP_biquad (f32 coeffs) vs ref!
    {
        double c[5] = { (double)(1.0f - rf), 0, 0, (double)(-rf), 0 };
        vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(c, 1);
        float delay[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float out[1024];
        vDSP_biquad(s, delay, ramp, 1, out, 1, 512);
        vDSP_biquad(s, delay, ramp + 512, 1, out + 512, 1, 512);
        printf("First 12 samples (ref vs vDSP_biquad f32):\n");
        for (int i = 0; i < 12; i++) {
            printf("  n=%2d: ref=%.9f(%#x) pred=%.9f(%#x) ulp=%+d\n",
                   i, ref[i], bits(ref[i]), out[i], bits(out[i]), (int)bits(out[i]) - (int)bits(ref[i]));
        }
        vDSP_biquad_DestroySetup(s);
    }
    return 0;
}
