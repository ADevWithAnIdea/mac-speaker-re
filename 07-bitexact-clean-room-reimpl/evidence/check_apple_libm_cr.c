#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    const int N = 100000;
    int d_exp=0, d_log=0, d_log10=0, d_tanh=0, d_sin=0, d_cos=0, d_tan=0, d_pow=0, d_exp10=0;
    for (int i = 1; i <= N; i++) {
        float x = -10.0f + 20.0f * (float)i / (float)N;
        float xp = 1e-6f + 10.0f * (float)i / (float)N;
        float xt = -3.0f + 6.0f * (float)i / (float)N;
        if (bits(expf(x))    != bits((float)exp((double)x)))    d_exp++;
        if (bits(logf(xp))   != bits((float)log((double)xp)))   d_log++;
        if (bits(log10f(xp)) != bits((float)log10((double)xp))) d_log10++;
        if (bits(tanhf(xt))  != bits((float)tanh((double)xt)))  d_tanh++;
        if (bits(sinf(x))    != bits((float)sin((double)x)))    d_sin++;
        if (bits(cosf(x))    != bits((float)cos((double)x)))    d_cos++;
        if (bits(tanf(xt))   != bits((float)tan((double)xt)))   d_tan++;
        if (bits(powf(10.0f, x*0.2f)) != bits((float)pow(10.0, (double)(x*0.2f)))) d_pow++;
    }
    printf("macOS ARM64 f32 libm vs (float)f64_ref (N=%d):\n", N);
    printf("  expf   : %6d/%d diffs (%.3f%%)\n", d_exp,   N, 100.0*d_exp/N);
    printf("  logf   : %6d/%d diffs (%.3f%%)\n", d_log,   N, 100.0*d_log/N);
    printf("  log10f : %6d/%d diffs (%.3f%%)\n", d_log10, N, 100.0*d_log10/N);
    printf("  tanhf  : %6d/%d diffs (%.3f%%)\n", d_tanh,  N, 100.0*d_tanh/N);
    printf("  sinf   : %6d/%d diffs (%.3f%%)\n", d_sin,   N, 100.0*d_sin/N);
    printf("  cosf   : %6d/%d diffs (%.3f%%)\n", d_cos,   N, 100.0*d_cos/N);
    printf("  tanf   : %6d/%d diffs (%.3f%%)\n", d_tan,   N, 100.0*d_tan/N);
    printf("  powf10 : %6d/%d diffs (%.3f%%)\n", d_pow,   N, 100.0*d_pow/N);
    return 0;
}
