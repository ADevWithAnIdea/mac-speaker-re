#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct {
    uint32_t start, end;
    uint32_t diffs_u[1024];
    int ndiffs;
    uint64_t total_diffs;
} Task;

static void *worker(void *arg) {
    Task *t = (Task *)arg;
    int nd = 0;
    uint64_t tot = 0;
    for (uint32_t u = t->start; u < t->end; u++) {
        float x = u2f(u);
        float y = log10f(x);
        float r = (float)log10((double)x);
        if (f2u(y) != f2u(r)) {
            tot++;
            if (nd < 1024) t->diffs_u[nd++] = u;
        }
    }
    t->ndiffs = nd;
    t->total_diffs = tot;
    return NULL;
}

int main(void) {
    const int NT = 8;
    pthread_t th[8];
    Task tasks[8];
    uint32_t u_begin = 0x00000001u, u_end = 0x7f800000u;
    uint32_t span = (u_end - u_begin) / NT;
    for (int i = 0; i < NT; i++) {
        tasks[i].start = u_begin + i * span;
        tasks[i].end = (i == NT - 1) ? u_end : (u_begin + (i + 1) * span);
        pthread_create(&th[i], NULL, worker, &tasks[i]);
    }
    uint64_t tot = 0, near1 = 0, gt_half = 0, far_gt_500001 = 0;
    for (int i = 0; i < NT; i++) {
        pthread_join(th[i], NULL);
        tot += tasks[i].total_diffs;
        for (int j = 0; j < tasks[i].ndiffs; j++) {
            uint32_t u = tasks[i].diffs_u[j];
            float x = u2f(u);
            float y = log10f(x);
            double ref = log10((double)x);
            float rf = (float)ref;
            uint32_t urf = f2u(rf);
            int eb = (int)((urf >> 23) & 0xff);
            double ulp = ldexp(1.0, eb - 127 - 23);
            double ulp_dn = ((urf & 0x7fffffu) == 0) ? (ulp * 0.5) : ulp;
            double e = ((double)y - ref) / ulp;
            double dist_from_half = fabs(e) - 0.5;
            if (x > 0.5f && x < 2.0f) near1++;
            if (dist_from_half > 1e-6) {
                far_gt_500001++;
                if (far_gt_500001 <= 30) {
                    printf("  BIG x=0x%08x (%.9g): y=0x%08x ref=0x%08x e=%+.8f (extra=%.6e ULP)\n",
                           u, x, f2u(y), urf, e, dist_from_half);
                }
            }
            if (fabs(e) > 0.5000001) gt_half++;
        }
    }
    printf("Total log10f diffs vs (float)log10((double)x): %llu\n", tot);
    printf("  in (0.5, 2.0): %llu\n", near1);
    printf("  |e| > 0.5000001: %llu\n", gt_half);
    printf("  |e| > 0.500001:  %llu\n", far_gt_500001);

    // Also check edge cases of log10f
    printf("\n=== LOG10F EDGE CASES ===\n");
    uint32_t edges[] = {
        0x00000000, 0x80000000, 0x80000001, 0xbf800000,
        0x3f800000, 0x41200000, 0x42c80000, 0x447a0000,
        0x7f800000, 0xff800000, 0x7fc00000, 0x7fc00001, 0x7f800001, 0xffc00001
    };
    for (size_t i = 0; i < sizeof(edges)/sizeof(edges[0]); i++) {
        float x = u2f(edges[i]);
        float y = log10f(x);
        printf("  x=0x%08x (%g) -> log10f=0x%08x (%g)\n", edges[i], x, f2u(y), y);
    }

    // Check log10f on [0.99, 1.01] via Vernier!
    printf("\n=== LOG10F VERNIER NEAR x = 1.0 [0.95, 1.05] ===\n");
    for (int b = 0; b < 20; b++) {
        double xa = 0.95 + b * 0.005, xb = xa + 0.005;
        uint32_t ua = f2u((float)xa), ub = f2u((float)xb);
        uint64_t up = 0, dn = 0;
        double mxu = 0, mxd = 0;
        for (uint32_t u = ua; u < ub; u++) {
            float x = u2f(u);
            float y = log10f(x);
            double ref = log10((double)x);
            float rf = (float)ref;
            uint32_t urf = f2u(rf);
            if (f2u(y) != urf) {
                int eb = (int)((urf >> 23) & 0xff);
                double ulp = ldexp(1.0, eb - 127 - 23);
                double e = ((double)y - ref) / ulp;
                if (e > 0) { up++; if (e - 0.5 > mxu) mxu = e - 0.5; }
                else { dn++; if (-e - 0.5 > mxd) mxd = -e - 0.5; }
            }
        }
        printf("  [%.3f, %.3f]: up=%3llu(extra +%.6f) dn=%3llu(extra -%.6f)\n", xa, xb, up, mxu, dn, mxd);
    }
    return 0;
}
