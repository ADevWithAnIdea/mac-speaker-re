/* Step 12: Check delta position of INV_640, check beta of FWD_640 across sh=0,1,2,10,128, and test what else is in ref512! */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void check_sh(const float *ref512, int sh, int delay) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);

    float *tmp = calloc(N, sizeof(float)), *out = calloc(N, sizeof(float));
    float *xr = calloc(N2, sizeof(float)), *xi = calloc(N2, sizeof(float));
    float *Xr = calloc(N2, sizeof(float)), *Xi = calloc(N2, sizeof(float));
    float *hr = calloc(N2, sizeof(float)), *hi = calloc(N2, sizeof(float));
    float *Hr = calloc(N2, sizeof(float)), *Hi = calloc(N2, sizeof(float));
    float *Yr = calloc(N2, sizeof(float)), *Yi = calloc(N2, sizeof(float));
    float *yr = calloc(N2, sizeof(float)), *yi = calloc(N2, sizeof(float));
    DSPSplitComplex xs={xr,xi}, hs={hr,hi}, Hs={Hr,Hi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};

    /* Verify where INV_640 puts delta[138] */
    if (sh == 0) {
        size_t pos = 138;
        Yr[0] = 1.0f / (float)N; Yi[0] = 1.0f / (float)N;
        for (size_t k = 1; k < N2; k++) {
            double ang = -2.0 * M_PI * (double)k * (double)pos / (double)N;
            Yr[k] = (float)(cos(ang) / (double)N);
            Yi[k] = (float)(sin(ang) / (double)N);
        }
        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
        int pk = 0; for (int i = 1; i < (int)N; i++) if (fabsf(out[i]) > fabsf(out[pk])) pk = i;
        printf("Sanity check: INV_640(e^{-j2pik*138/640}) peak at %d, val=%.9f\n", pk, out[pk]);
    }

    int target = sh + delay;
    /* Test xoff = 128 + sh with:
     *   (a) pure FWD_640(delta[128 + sh])
     *   (b) pure INV_640(delta[128 + sh + delay]) read at roff=128
     *   (c) pure INV_640(delta[sh + delay]) read at roff=0
     *   (d) full zrop (xoff=128+sh, hoff=0, roff=128)
     *   (e) full zrop (xoff=128+sh, hoff=512, roff=0)
     */
    double ss = 0;
    for (int i = 0; i < 512; i++) if (i != target) ss += (double)ref512[i] * ref512[i];

    /* (a) pure FWD_640(delta[128 + sh]) */
    memset(tmp, 0, N*sizeof(float)); tmp[128 + sh] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    double sp = 0, dot = 0;
    for (int n = 0; n < 512; n++) {
        if (n == target) continue;
        int d = n - delay + 128;
        double acc = 0.5 * (double)Xr[0] + 0.5 * (double)Xi[0] * ((d & 1) ? -1.0 : 1.0);
        for (size_t k = 1; k < N2; k++) {
            double ang = 2.0 * M_PI * (double)k * (double)d / (double)N;
            acc += (double)Xr[k] * cos(ang) - (double)Xi[k] * sin(ang);
        }
        double v = acc / (double)N;
        sp += v * v; dot += (double)ref512[n] * v;
    }
    double corr_fwd = dot / sqrt(ss * sp);
    double beta_fwd = dot / sp;

    /* (b) pure INV_640 at roff=128 */
    size_t pos128 = (128 + target) % N;
    Yr[0] = 1.0f / (float)N; Yi[0] = ((pos128 & 1) ? -1.0f : 1.0f) / (float)N;
    for (size_t k = 1; k < N2; k++) {
        double ang = -2.0 * M_PI * (double)k * (double)pos128 / (double)N;
        Yr[k] = (float)(cos(ang) / (double)N);
        Yi[k] = (float)(sin(ang) / (double)N);
    }
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    sp = 0; dot = 0;
    for (int n = 0; n < 512; n++) if (n != target) { sp += (double)out[128+n]*out[128+n]; dot += (double)ref512[n]*out[128+n]; }
    double corr_inv128 = dot / sqrt(ss * sp);

    /* (c) pure INV_640 at roff=0 */
    size_t pos0 = target % N;
    Yr[0] = 1.0f / (float)N; Yi[0] = ((pos0 & 1) ? -1.0f : 1.0f) / (float)N;
    for (size_t k = 1; k < N2; k++) {
        double ang = -2.0 * M_PI * (double)k * (double)pos0 / (double)N;
        Yr[k] = (float)(cos(ang) / (double)N);
        Yi[k] = (float)(sin(ang) / (double)N);
    }
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    sp = 0; dot = 0;
    for (int n = 0; n < 512; n++) if (n != target) { sp += (double)out[n]*out[n]; dot += (double)ref512[n]*out[n]; }
    double corr_inv0 = dot / sqrt(ss * sp);

    /* (d) full zrop hoff=0 roff=128 */
    memset(tmp, 0, N*sizeof(float)); tmp[delay] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    float inv4N = 1.0f / (float)(4 * N);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    sp = 0; dot = 0;
    for (int n = 0; n < 512; n++) if (n != target) { sp += (double)out[128+n]*out[128+n]; dot += (double)ref512[n]*out[128+n]; }
    double corr_full128 = dot / sqrt(ss * sp);

    /* (e) full zrop hoff=512 roff=0 */
    memset(tmp, 0, N*sizeof(float)); tmp[512 + delay] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    sp = 0; dot = 0;
    for (int n = 0; n < 512; n++) if (n != target) { sp += (double)out[n]*out[n]; dot += (double)ref512[n]*out[n]; }
    double corr_full0 = dot / sqrt(ss * sp);

    /* (f) full zrop with h_rev at 128-delay (conj=-1), roff=0 */
    memset(tmp, 0, N*sizeof(float)); tmp[128 - delay] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    vDSP_zvmul(&Hs, 1, &Xs, 1, &Ys, 1, N2, -1); Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    sp = 0; dot = 0;
    for (int n = 0; n < 512; n++) if (n != target) { sp += (double)out[n]*out[n]; dot += (double)ref512[n]*out[n]; }
    double corr_rev0 = dot / sqrt(ss * sp);

    printf("sh=%3d: fwd=%+.4f (beta=%.3f) | inv128=%+.4f inv0=%+.4f | full128=%+.4f full0=%+.4f rev0=%+.4f\n",
           sh, corr_fwd, beta_fwd, corr_inv128, corr_inv0, corr_full128, corr_full0, corr_rev0);
    fflush(stdout);

    free(tmp); free(out); free(xr); free(xi); free(Xr); free(Xi);
    free(hr); free(hi); free(Hr); free(Hi); free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
