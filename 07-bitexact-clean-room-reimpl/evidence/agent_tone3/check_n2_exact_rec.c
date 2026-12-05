#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

int main(void) {
    float ref[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/shelf32k_N2_6dB.f32", "rb");
    fread(ref, 4, 512, f); fclose(f);

    const double PId = 3.14159265358979323846;
    double wc = tan(PId * sqrt(6000.0 * 3000.0) / 48000.0);
    double G = pow(10.0, 6.0 / 20.0), gp = pow(G, 0.25), c = sqrt(2.0);
    double wp = wc * gp, dp = 1.0 + c*wp + wp*wp;
    double a1d = 2.0*(wp*wp - 1.0)/dp, a2d = (1.0 - c*wp + wp*wp)/dp;
    float a1f = (float)a1d, a2f = (float)a2d;

    int bad_f = 0, bad_d = 0;
    printf("n  | ref            | f64(f32_a) ulp | f64(f64_a) ulp | f32_fma ulp\n");
    for (int n = 3; n <= 30; n++) {
        float pf = (float)(-(double)a1f * (double)ref[n-1] - (double)a2f * (double)ref[n-2]);
        float pd = (float)(-a1d * (double)ref[n-1] - a2d * (double)ref[n-2]);
        float pfma = fmaf(-a1f, ref[n-1], -a2f * ref[n-2]);
        int uf = ulpd(pf, ref[n]), ud = ulpd(pd, ref[n]), ufma = ulpd(pfma, ref[n]);
        if (uf) bad_f++;
        if (ud) bad_d++;
        printf("%2d | %+14.8g | %+14d | %+14d | %+11d\n", n, ref[n], uf, ud, ufma);
    }
    printf("bad [3..30]: f64(f32_a)=%d/28, f64(f64_a)=%d/28\n", bad_f, bad_d);
    return 0;
}
