#include <math.h>
#include <stdio.h>

static void show_tail(const char *nm, const char *path, int t0, int t1) {
    float ref[512];
    FILE *f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
    printf("=== %s ===\n", nm);
    for (int t = t0; t <= t1; t += 10) {
        if (ref[t] != 0.0f && ref[t-1] != 0.0f)
            printf("  t=%3d: h=%.6e  h[t]/h[t-1]=%.9f\n", t, ref[t], (double)ref[t]/(double)ref[t-1]);
    }
    /* Fit pole over [t0..t1] */
    double num=0, den=0;
    for (int t = t0; t <= t1; t++) {
        num += (double)ref[t]*ref[t-1];
        den += (double)ref[t-1]*ref[t-1];
    }
    if (den > 0) printf("  tail pole [%d..%d] = %.10f (float=%.9g)\n", t0, t1, num/den, (float)(num/den));
}

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char p[256];
    const double PId = 3.14159265358979323846;
    snprintf(p, sizeof(p), "%s/shelf_N1_6dB.f32", S);
    show_tail("N1_6dB (fc=2000)", p, 240, 380);
    double wc2k = tan(PId * 2000.0 / 48000.0);
    printf("  exact (1-tan(pi*2000/48k))/(1+tan) = %.10f\n", (1.0-wc2k)/(1.0+wc2k));

    snprintf(p, sizeof(p), "%s/shelf_N1_3dB.f32", S);
    show_tail("N1_3dB (fc=4242.64)", p, 120, 220);
    double wc4k = tan(PId * sqrt(6000.0*3000.0) / 48000.0);
    printf("  exact (1-tan(pi*4242.64/48k))/(1+tan) = %.10f\n", (1.0-wc4k)/(1.0+wc4k));

    snprintf(p, sizeof(p), "%s/shelf32k_N1_orig.f32", S);
    show_tail("N1_orig (fc=1257.34)", p, 300, 500);
    double wc_o = tan(PId * sqrt(1539.9212646484375*1026.6142578125) / 48000.0);
    printf("  exact (1-tan(pi*1257.34/48k))/(1+tan) = %.10f\n", (1.0-wc_o)/(1.0+wc_o));
    return 0;
}
