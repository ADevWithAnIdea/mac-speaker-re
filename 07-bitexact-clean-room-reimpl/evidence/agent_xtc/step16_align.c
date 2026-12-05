/* Test ALL alignment combinations for FWD(X), FWD(H), INV(Y) independently! */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *alloc_al(size_t n, int mode) {
    /* mode 0: %64==0, mode 1: %64==16, mode 2: %64==4 */
    void *p = NULL;
    posix_memalign(&p, 4096, (n + 64) * sizeof(float));
    memset(p, 0, (n + 64) * sizeof(float));
    float *f = (float *)p;
    if (mode == 1) return f + 4;
    if (mode == 2) return f + 1;
    return f;
}

void sweep_indep_align(const float *ref512, int sh, int delay) {
    const size_t N = 640, N2 = 320;
    int target = sh + delay;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);

    float *tmp = alloc_al(N, 0), *out = alloc_al(N, 0);
    float inv4N = 1.0f / (float)(4 * N);

    /* Precompute 3 alignment versions of X (in_al x out_al -> actually test in_al==out_al in {0,1,2} plus mixed {0,1}) */
    /* Actually test all 2^6 = 64 combinations of (x_in, x_out, h_in, h_out, y_in, y_out) in {0, 1}! */
    double ss = 0;
    for (int i = 0; i < 512; i++) if (i != target) ss += (double)ref512[i]*ref512[i];

    double best_corr = -1.0;
    int best_eq = 0;
    int best_cfg[7] = {0};

    float *Xr_arr[4], *Xi_arr[4], *Hr_arr[4], *Hi_arr[4];
    for (int m = 0; m < 4; m++) {
        int ai = m & 1, ao = (m >> 1) & 1;
        float *xr = alloc_al(N2, ai), *xi = alloc_al(N2, ai);
        Xr_arr[m] = alloc_al(N2, ao); Xi_arr[m] = alloc_al(N2, ao);
        memset(tmp, 0, N*sizeof(float)); tmp[128 + sh] = 1.0f;
        DSPSplitComplex xs = {xr, xi};
        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
        vDSP_DFT_Execute(fwd, xr, xi, Xr_arr[m], Xi_arr[m]);

        float *hr = alloc_al(N2, ai), *hi = alloc_al(N2, ai);
        Hr_arr[m] = alloc_al(N2, ao); Hi_arr[m] = alloc_al(N2, ao);
        memset(tmp, 0, N*sizeof(float)); tmp[512 + delay] = 1.0f;
        DSPSplitComplex hs = {hr, hi};
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
        vDSP_DFT_Execute(fwd, hr, hi, Hr_arr[m], Hi_arr[m]);
        vDSP_vsmul(Hr_arr[m], 1, &inv4N, Hr_arr[m], 1, N2);
        vDSP_vsmul(Hi_arr[m], 1, &inv4N, Hi_arr[m], 1, N2);
    }

    for (int mx = 0; mx < 4; mx++) {
        DSPSplitComplex Xs = {Xr_arr[mx], Xi_arr[mx]};
        for (int mh = 0; mh < 4; mh++) {
            DSPSplitComplex Hs = {Hr_arr[mh], Hi_arr[mh]};
            for (int my = 0; my < 4; my++) {
                int yai = my & 1, yao = (my >> 1) & 1;
                float *Yr = alloc_al(N2, yai), *Yi = alloc_al(N2, yai);
                float *yr = alloc_al(N2, yao), *yi = alloc_al(N2, yao);
                DSPSplitComplex Ys = {Yr, Yi}, ys = {yr, yi};
                vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
                Yr[0] = Xs.realp[0] * Hs.realp[0];
                Yi[0] = Xs.imagp[0] * Hs.imagp[0];
                vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
                vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);

                int eq = 0; double sp = 0, dot = 0;
                for (int i = 0; i < 512; i++) {
                    uint32_t ua, ub; memcpy(&ua, &ref512[i], 4); memcpy(&ub, &out[i], 4);
                    if (ua == ub) eq++;
                    if (i != target) { sp += (double)out[i]*out[i]; dot += (double)ref512[i]*out[i]; }
                }
                double corr = dot / sqrt(ss * sp);
                if (corr > best_corr || eq > best_eq) {
                    if (corr > best_corr) { best_corr = corr; best_cfg[0]=mx; best_cfg[1]=mh; best_cfg[2]=my; }
                    if (eq > best_eq) best_eq = eq;
                }
                if (eq >= 50 || corr > 0.70) {
                    printf("  HIT mx=%d mh=%d my=%d: eq=%3d/512 corr=%+.6f\n", mx, mh, my, eq, corr);
                }
            }
        }
    }
    printf("sh=%3d delay=%2d best: eq=%3d/512 corr=%+.6f at mx=%d mh=%d my=%d\n",
           sh, delay, best_eq, best_corr, best_cfg[0], best_cfg[1], best_cfg[2]);
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
