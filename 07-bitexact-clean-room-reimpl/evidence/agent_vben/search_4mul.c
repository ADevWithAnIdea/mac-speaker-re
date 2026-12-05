
#include <stdint.h>
#include <string.h>
#include <math.h>
static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Search all (d0, d1, d2, d3) in [-R, R]^4 around b0[0..3] (already ordered in perm!)
// mode: 0=pre6 (up0*c0*c1*c2*c3), 1=post6 (yl0*c0*c1*c2*c3*6), 2=fold6 (yl0*c0*c1*c2*c3)
void search_4mul(const float *yl0, const float *up0, const uint32_t *h_ora, int N,
                 const uint32_t *base4, int R, int mode, double target_prod,
                 int *best_cnt, int *best_d) {
    int bc = -1;
    int bd[4] = {0,0,0,0};
    double tol = target_prod * 2e-7; // +-3 ULP of product!
    for (int d0 = -R; d0 <= R; d0++) {
        float c0 = u2f(base4[0] + (uint32_t)d0);
        for (int d1 = -R; d1 <= R; d1++) {
            float c1 = u2f(base4[1] + (uint32_t)d1);
            double p01 = (double)c0 * (double)c1;
            for (int d2 = -R; d2 <= R; d2++) {
                float c2 = u2f(base4[2] + (uint32_t)d2);
                double p012 = p01 * (double)c2;
                for (int d3 = -R; d3 <= R; d3++) {
                    float c3 = u2f(base4[3] + (uint32_t)d3);
                    double prod = p012 * (double)c3;
                    if (fabs(prod - target_prod) > tol) continue;
                    int cnt = 0;
                    for (int k = 0; k < N; k++) {
                        float v = (mode == 0) ? up0[k] : yl0[k];
                        v = (((v * c0) * c1) * c2) * c3;
                        if (mode == 1) v *= 6.0f;
                        if (f2u(v) == h_ora[k]) cnt++;
                    }
                    if (cnt > bc) {
                        bc = cnt;
                        bd[0]=d0; bd[1]=d1; bd[2]=d2; bd[3]=d3;
                    }
                }
            }
        }
    }
    *best_cnt = bc;
    for (int i = 0; i < 4; i++) best_d[i] = bd[i];
}
