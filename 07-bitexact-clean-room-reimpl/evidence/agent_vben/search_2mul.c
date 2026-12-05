
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Exhaustive search over all 2^23 mantissas M1 in [1.0, 2.0) for:
//   v[k] = (yl0[k] * M1) * M2  matching h_ora[k] on k=0..N-1!
void search_2mul(const float *yl0, const uint32_t *h_ora, int N, double g6,
                 uint32_t *best_m1, uint32_t *best_m2, int *best_cnt) {
    int max_c = -1;
    uint32_t bm1 = 0, bm2 = 0;
    uint32_t start = 0x3f800000u; // 1.0f
    for (uint32_t m = 0; m < (1u << 23); m++) {
        float c1 = u2f(start | m);
        float c2_0 = (float)(g6 / (double)c1);
        uint32_t u2 = f2u(c2_0);
        // Check u2-1, u2, u2+1 on first 8 samples as fast filter!
        for (int d = -1; d <= 1; d++) {
            float c2 = u2f(u2 + (uint32_t)d);
            // Fast check k=0, 1, 7, 8
            if (f2u((yl0[0] * c1) * c2) != h_ora[0]) continue;
            if (f2u((yl0[1] * c1) * c2) != h_ora[1]) continue;
            if (f2u((yl0[7] * c1) * c2) != h_ora[7]) continue;
            if (f2u((yl0[8] * c1) * c2) != h_ora[8]) continue;
            int cnt = 0;
            for (int k = 0; k < N; k++) {
                if (f2u((yl0[k] * c1) * c2) == h_ora[k]) cnt++;
            }
            if (cnt > max_c) {
                max_c = cnt;
                bm1 = start | m;
                bm2 = u2 + (uint32_t)d;
            }
        }
    }
    *best_m1 = bm1;
    *best_m2 = bm2;
    *best_cnt = max_c;
}
