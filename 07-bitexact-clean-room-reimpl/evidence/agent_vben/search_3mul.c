
#include <stdint.h>
#include <string.h>
#include <math.h>
static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Exhaustive search over all 2^23 mantissas c1 in [1, 2) for:
// mode=0: (yl0 * c1) * c2             (c1*c2 = 6*g)
// mode=1: ((6*yl0) * c1) * c2         (c1*c2 = g)
// mode=2: ((yl0 * c1) * c2) * 6       (c1*c2 = g)
// mode=3: ((yl0 * c1) * 6) * c2       (c1*c2 = g)
void search_3mul(const float *yl0, const float *up0, const uint32_t *h_ora, int N,
                 double prod_tgt, int mode,
                 uint32_t *best_c1, uint32_t *best_c2, int *best_cnt) {
    int bc = -1;
    uint32_t b1 = 0, b2 = 0;
    uint32_t start = 0x3f800000u;
    for (uint32_t m = 0; m < (1u << 23); m++) {
        float c1 = u2f(start | m);
        float c2_0 = (float)(prod_tgt / (double)c1);
        uint32_t u2 = f2u(c2_0);
        for (int d = -2; d <= 2; d++) {
            float c2 = u2f(u2 + (uint32_t)d);
            // Fast 3-sample filter on k=0, 1, 2 (require at least 2/3 match to enter full loop, or 3/3!)
            int hit = 0;
            for (int k = 0; k < 4; k++) {
                float v;
                if (mode == 0)      v = (yl0[k] * c1) * c2;
                else if (mode == 1) v = (up0[k] * c1) * c2;
                else if (mode == 2) v = ((yl0[k] * c1) * c2) * 6.0f;
                else                v = ((yl0[k] * c1) * 6.0f) * c2;
                if (f2u(v) == h_ora[k]) hit++;
            }
            if (hit < 4) continue;
            int cnt = 4;
            for (int k = 4; k < N; k++) {
                float v;
                if (mode == 0)      v = (yl0[k] * c1) * c2;
                else if (mode == 1) v = (up0[k] * c1) * c2;
                else if (mode == 2) v = ((yl0[k] * c1) * c2) * 6.0f;
                else                v = ((yl0[k] * c1) * 6.0f) * c2;
                if (f2u(v) == h_ora[k]) cnt++;
            }
            if (cnt > bc) {
                bc = cnt; b1 = start | m; b2 = u2 + (uint32_t)d;
            }
        }
    }
    *best_c1 = b1; *best_c2 = b2; *best_cnt = bc;
}
