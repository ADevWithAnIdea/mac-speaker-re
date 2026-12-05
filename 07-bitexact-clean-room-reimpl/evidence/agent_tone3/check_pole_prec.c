#include <math.h>
#include <stdio.h>
#include <stdint.h>

static void check_tail(const char *nm, const char *path) {
    float ref[512];
    FILE *f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
    printf("=== %s ===\n", nm);
    int ranges[5][2] = {{2, 20}, {20, 60}, {60, 120}, {120, 220}, {220, 350}};
    for (int r = 0; r < 5; r++) {
        double num = 0, den = 0;
        for (int k = ranges[r][0]; k < ranges[r][1]; k++) {
            num += (double)ref[k] * ref[k-1];
            den += (double)ref[k-1] * ref[k-1];
        }
        double p = num / den;
        printf("  k=[%3d..%3d]: p = %.12f (nearest f32 = %.12f, diff = %+.3e)\n",
               ranges[r][0], ranges[r][1], p, (double)(float)p, p - (double)(float)p);
    }
    /* Check exact double pole for N1_orig with PId vs PIf vs float sqrt(f0*f1)! */
}

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char p[256];
    snprintf(p, sizeof(p), "%s/shelf32k_N1_orig.f32", S); check_tail("N1_orig", p);
    snprintf(p, sizeof(p), "%s/shelf32k_N1_LS.f32", S);   check_tail("N1_LS", p);
    snprintf(p, sizeof(p), "%s/shelf_N1_6dB.f32", S);    check_tail("N1_6dB", p);
    snprintf(p, sizeof(p), "%s/shelf_N1_cut.f32", S);    check_tail("N1_cut", p);

    /* Compare N1_orig pole against PId, PIf, f32 f0/f1/g formulas! */
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    float f0f = 1539.9212646484375f, f1f = 1026.6142578125f, gf = 1.3668289184570312f;
    double wc_d = tan(PId * sqrt((double)f0f * (double)f1f) / 48000.0);
    double wc_f = tan((double)PIf * sqrt((double)f0f * (double)f1f) / 48000.0);
    double wc_sf = tan((double)PIf * (double)sqrtf(f0f * f1f) / 48000.0);
    double A_d = pow(10.0, (double)gf / 40.0);
    double A_f = sqrtf(powf(10.0f, gf / 20.0f));
    printf("\nN1_orig pole candidates:\n");
    printf("  PId + A_d:  %.12f\n", (1.0 - wc_d*A_d)/(1.0 + wc_d*A_d));
    printf("  PIf + A_d:  %.12f\n", (1.0 - wc_f*A_d)/(1.0 + wc_f*A_d));
    printf("  PIf+sf+A_f: %.12f\n", (1.0 - wc_sf*A_f)/(1.0 + wc_sf*A_f));
    /* Wait: what about 2-section with DIFFERENT poles, or what about a1_f32? */
    return 0;
}
