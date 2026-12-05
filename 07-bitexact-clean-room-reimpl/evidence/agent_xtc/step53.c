
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL; posix_memalign(&p, 4096, (n + 128)*4); memset(p, 0, (n + 128)*4);
    return (float *)p;
}

void xray_1024(const float *hL_or, const float *hR_or,
               const float *W11r, const float *W11i, const float *W12r, const float *W12i) {
    /* First check exact length of hL_or (is it 1024 taps? check 1020..1030!) */
    printf("=== Check support length of BypassFIRopt=1 impulse response ===\n");
    for (int i = 1018; i < 1030; i++) {
        printf("  tap %4d: L=%+.9e R=%+.9e\n", i, hL_or[i], hR_or[i]);
    }
    /* Compute 1024-pt forward DFT of hL_or[0..1023] and hR_or[0..1023] in f64! */
    vDSP_DFT_SetupD fwdD = vDSP_DFT_zrop_CreateSetupD(NULL, 1024, vDSP_DFT_FORWARD);
    double hr[512], hi[512], Hr[512], Hi[512];

    for (int ch = 0; ch < 2; ch++) {
        const float *h = ch ? hR_or : hL_or;
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        for (int n = 0; n < 512; n++) { hr[n] = h[2*n]; hi[n] = h[2*n+1]; }
        vDSP_DFT_ExecuteD(fwdD, hr, hi, Hr, Hi);
        /* vDSP_DFT_zrop_FORWARD has factor 2! Divide by 2 to get exact spectrum H[k]! */
        for (int k = 0; k < 512; k++) { Hr[k] *= 0.5; Hi[k] *= 0.5; }
        printf("\n=== X-RAY SPECTRUM %s (Oracle 1024-pt FFT vs W) ===\n", ch ? "R (W12)" : "L (W11)");
        printf("  DC  bin 0: Oracle=%.9f (W[0]=%.9f)\n", Hr[0], Wr[0]);
        printf("  Nyq bin512: Oracle=%.9f (W[511]=(%+.9f, %+.9f), |W511|=%.9f)\n",
               Hi[0], Wr[511], Wi[511], hypot(Wr[511], Wi[511]));

        /* Compare bins k=1..511! */
        double max_dr = 0, max_di = 0; int max_kr = 0, max_ki = 0;
        int n_gt_1e5 = 0, n_gt_1e6 = 0;
        for (int k = 1; k < 512; k++) {
            double dr = Hr[k] - (double)Wr[k];
            double di = Hi[k] - (double)Wi[k];
            if (fabs(dr) > max_dr) { max_dr = fabs(dr); max_kr = k; }
            if (fabs(di) > max_di) { max_di = fabs(di); max_ki = k; }
            if (hypot(dr, di) > 1e-5) n_gt_1e5++;
            if (hypot(dr, di) > 1e-6) n_gt_1e6++;
        }
        printf("  k=1..511 max_dr=%.3e (at k=%d), max_di=%.3e (at k=%d) | >1e-5: %d, >1e-6: %d\n",
               max_dr, max_kr, max_di, max_ki, n_gt_1e5, n_gt_1e6);
        printf("  First 10 bins k=1..10 (Oracle - W):\n");
        for (int k = 1; k <= 10; k++) {
            printf("    k=%3d: Or=(%+.7f,%+.7f) W=(%+.7f,%+.7f) d=(%+.2e,%+.2e)\n",
                   k, Hr[k], Hi[k], Wr[k], Wi[k], Hr[k]-Wr[k], Hi[k]-Wi[k]);
        }
        printf("  Last 5 bins k=507..511 (Oracle - W):\n");
        for (int k = 507; k <= 511; k++) {
            printf("    k=%3d: Or=(%+.7f,%+.7f) W=(%+.7f,%+.7f) d=(%+.2e,%+.2e)\n",
                   k, Hr[k], Hi[k], Wr[k], Wi[k], Hr[k]-Wr[k], Hi[k]-Wi[k]);
        }
        printf("  Worst bins:\n");
        for (int k = 1; k < 512; k++) {
            double e = hypot(Hr[k]-Wr[k], Hi[k]-Wi[k]);
            if (e > 0.5 * fmax(max_dr, max_di)) {
                printf("    k=%3d: Or=(%+.7f,%+.7f) W=(%+.7f,%+.7f) d=(%+.2e,%+.2e)\n",
                       k, Hr[k], Hi[k], Wr[k], Wi[k], Hr[k]-Wr[k], Hi[k]-Wi[k]);
            }
        }
    }

    /* Also compare hL_or[0..1023] directly against inv1k(W with r0=1, i0=-|W511|)! */
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024];
    memcpy(r512, W11r, 512*4); memcpy(i512, W11i, 512*4);
    r512[0] = 1.0f; i512[0] = -hypotf(W11r[511], W11i[511]);
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    DSPSplitComplex O={o512r,o512i}; vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
    float sc=1.0f/1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
    float mx = 0; int eq = 0;
    for (int n=0; n<1024; n++) {
        uint32_t ua, ub; memcpy(&ua, &hL_or[n], 4); memcpy(&ub, &h1k[n], 4);
        if (ua == ub) eq++;
        float d = fabsf(hL_or[n] - h1k[n]); if (d > mx) mx = d;
    }
    printf("\n=== Direct 1024-tap compare (hL_or vs inv1k(W11, r0=1, nyq=-|W511|)) ===\n");
    printf("  eq=%d/1024, max_abs=%.3e\n", eq, mx);
    for (int n = 0; n < 10; n++) {
        printf("  tap %2d: oracle=%+.9f ours=%+.9f diff=%+.3e\n", n, hL_or[n], h1k[n], hL_or[n]-h1k[n]);
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
    vDSP_DFT_DestroySetupD(fwdD);
}
