#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void check_vvtanhf_len_invariance(void) {
    printf("=== VVTANHF LENGTH & ALIGNMENT INVARIANCE ===\n");
    float in[64], out_bulk[64], out_one[64];
    for (int i = 0; i < 64; i++) in[i] = 0.01f * (i + 1) + 0.001234f * (i % 7);
    int n64 = 64;
    vvtanhf(out_bulk, in, &n64);
    int diffs_n1 = 0, diffs_scalar_tanhf = 0;
    for (int i = 0; i < 64; i++) {
        int n1 = 1;
        vvtanhf(&out_one[i], &in[i], &n1);
        if (f2u(out_one[i]) != f2u(out_bulk[i])) diffs_n1++;
        if (f2u(out_bulk[i]) != f2u(tanhf(in[i]))) diffs_scalar_tanhf++;
    }
    printf("  n=64 vs n=1 diffs: %d / 64\n", diffs_n1);
    printf("  vvtanhf(n=64) vs libm tanhf diffs: %d / 64\n", diffs_scalar_tanhf);

    // Check odd lengths 1,2,3,5,7,15,17
    int lens[] = {1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 33};
    for (size_t li = 0; li < sizeof(lens)/sizeof(lens[0]); li++) {
        int n = lens[li];
        float out[64];
        vvtanhf(out, in, &n);
        int d = 0;
        for (int i = 0; i < n; i++) if (f2u(out[i]) != f2u(out_bulk[i])) d++;
        if (d > 0) printf("  LEN %d differs from n=64 at %d positions!\n", n, d);
    }
    printf("  (if no LEN lines printed, vvtanhf is 100%% length-invariant!)\n");
}

static void probe_vvtanhf_spectrum(void) {
    printf("\n=== VVTANHF SPECTROSCOPY ===\n");
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *out = malloc(CHUNK * sizeof(float));

    // Check odd symmetry on sample
    uint64_t asym = 0;
    for (int i = 0; i < CHUNK; i++) in[i] = u2f(0x38000000u + i * 2048);
    int n = CHUNK;
    vvtanhf(out, in, &n);
    float *in_neg = malloc(CHUNK * sizeof(float));
    float *out_neg = malloc(CHUNK * sizeof(float));
    for (int i = 0; i < CHUNK; i++) in_neg[i] = -in[i];
    vvtanhf(out_neg, in_neg, &n);
    for (int i = 0; i < CHUNK; i++) {
        if (f2u(out_neg[i]) != (f2u(out[i]) ^ 0x80000000u)) asym++;
    }
    printf("vvtanhf odd symmetry violations (65536 pts): %llu\n", asym);
    free(in_neg); free(out_neg);

    // Find saturation threshold where vvtanhf(x) == 1.0f
    uint32_t first_one = 0;
    for (uint32_t u = 0x41000000u; u < 0x41400000u; u += CHUNK) {
        for (int i = 0; i < CHUNK; i++) in[i] = u2f(u + i);
        vvtanhf(out, in, &n);
        for (int i = 0; i < CHUNK; i++) {
            if (out[i] == 1.0f) { first_one = u + i; goto got_one; }
        }
    }
got_one:
    {
        float x0 = u2f(first_one - 1), x1 = u2f(first_one), y0, y1;
        int n1 = 1;
        vvtanhf(&y0, &x0, &n1);
        vvtanhf(&y1, &x1, &n1);
        printf("vvtanhf first == 1.0f: 0x%08x (%.9g) -> 0x%08x; prev 0x%08x -> 0x%08x (%.9g)\n",
               first_one, x1, f2u(y1), first_one - 1, f2u(y0), y0);
    }

    // Coarse error profile across [0.001, 10.0]
    double edges[] = {
        0.001, 0.01, 0.05, 0.1, 0.125, 0.2, 0.25, 0.3, 0.4, 0.5, 0.5493,
        0.6, 0.7, 0.75, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 8.0, 9.1
    };
    int ne = (int)(sizeof(edges)/sizeof(edges[0]));
    printf("\nvvtanhf error profile vs (float)tanh((double)x) and vs libm tanhf:\n");
    for (int ei = 0; ei < ne - 1; ei++) {
        uint32_t ua = f2u((float)edges[ei]), ub = f2u((float)edges[ei+1]);
        uint64_t cnt = 0, diffs = 0, diff_libm = 0, diff_gt1 = 0, up = 0, dn = 0;
        double max_up = 0, max_dn = 0, sum_e = 0;
        for (uint32_t u = ua; u < ub; u += CHUNK) {
            int k = (ub - u < (uint32_t)CHUNK) ? (int)(ub - u) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvtanhf(out, in, &k);
            for (int i = 0; i < k; i++) {
                float x = in[i], y = out[i];
                double ref = tanh((double)x);
                float rf = (float)ref;
                uint32_t urf = f2u(rf), uy = f2u(y);
                int eb = (int)((urf >> 23) & 0xff);
                double ulp = ldexp(1.0, eb - 127 - 23);
                double ulp_dn = ((urf & 0x7fffffu) == 0) ? (ulp * 0.5) : ulp;
                sum_e += ((double)y - ref) / ulp;
                if (uy != urf) {
                    diffs++;
                    int32_t du = (int32_t)uy - (int32_t)urf;
                    if (du < -1 || du > 1) diff_gt1++;
                    double d = ref - (double)rf;
                    if (uy > urf) {
                        double e = ((double)y - ref) / ulp - 0.5;
                        if (e > max_up) max_up = e;
                        up++;
                    } else {
                        double e = (ref - (double)y) / ulp - 0.5;
                        if (e > max_dn) max_dn = e;
                        dn++;
                    }
                }
                if (uy != f2u(tanhf(x))) diff_libm++;
                cnt++;
            }
        }
        printf("  [%6.4f,%6.4f]: diffs=%6llu(%5.2f%% gt1=%llu) vs_libm=%6llu(%5.2f%%) mean=%+7.4f max_up=%+.4f max_dn=%-.4f\n",
               edges[ei], edges[ei+1], diffs, 100.0*diffs/cnt, diff_gt1, diff_libm, 100.0*diff_libm/cnt,
               sum_e/cnt, max_up, -max_dn);
    }

    // Check edge cases of vvtanhf
    printf("\n=== VVTANHF EDGE CASES ===\n");
    uint32_t ed[] = {
        0x00000000, 0x80000000, 0x00000001, 0x80000001,
        0x7f800000, 0xff800000, 0x7fc00000, 0x7fc00001, 0x7f800001, 0xffc00001
    };
    int ned = (int)(sizeof(ed)/sizeof(ed[0]));
    for (int i = 0; i < ned; i++) in[i] = u2f(ed[i]);
    vvtanhf(out, in, &ned);
    for (int i = 0; i < ned; i++) {
        printf("  x=0x%08x (%g) -> vvtanhf=0x%08x (%g)\n", ed[i], in[i], f2u(out[i]), out[i]);
    }
    free(in); free(out);
}

int main(void) {
    check_vvtanhf_len_invariance();
    probe_vvtanhf_spectrum();
    return 0;
}
