/* Find EXACT xoff (via pure FWD_640) and EXACT roff (via pure INV_640) across ALL 0..639! */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void find_exact_xoff_roff(const float *ref512) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);

    float *tmp = calloc(N, sizeof(float)), *out = calloc(N, sizeof(float));
    float *xr = calloc(N2, sizeof(float)), *xi = calloc(N2, sizeof(float));
    float *Xr = calloc(N2, sizeof(float)), *Xi = calloc(N2, sizeof(float));
    float *Yr = calloc(N2, sizeof(float)), *Yi = calloc(N2, sizeof(float));
    float *yr = calloc(N2, sizeof(float)), *yi = calloc(N2, sizeof(float));
    DSPSplitComplex xs={xr,xi}, ys={yr,yi};

    double ss = 0;
    for (int i = 0; i < 512; i++) if (i != 10) ss += (double)ref512[i] * ref512[i];

    printf("=== 1. Sweeping ALL xoff=0..639 (pure FWD_640 + ideal f64 H + ideal f64 IDFT) ===\n");
    for (size_t xoff = 0; xoff < N; xoff++) {
        memset(tmp, 0, N*sizeof(float)); tmp[xoff] = 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
        vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
        /* Ideal shift by (10 - xoff) so delta lands at n=10 */
        double sp = 0, dot = 0;
        for (int n = 0; n < 512; n++) {
            if (n == 10) continue;
            double acc = 0.5 * (double)Xr[0] + 0.5 * (double)Xi[0] * (((n + (int)xoff - 10) & 1) ? -1.0 : 1.0);
            for (size_t k = 1; k < N2; k++) {
                double ang = 2.0 * M_PI * (double)k * (double)(n + (int)xoff - 10) / (double)N;
                acc += (double)Xr[k] * cos(ang) - (double)Xi[k] * sin(ang);
            }
            double v = acc / (double)N;
            sp += v * v;
            dot += (double)ref512[n] * v;
        }
        double corr = (sp > 0) ? dot / sqrt(ss * sp) : 0.0;
        if (fabs(corr) > 0.30) {
            printf("  FWD xoff=%3zu: corr=%+.5f rms_p=%.3e\n", xoff, corr, sqrt(sp/511));
        }
    }

    printf("\n=== 2. Sweeping ALL roff=0..639 (ideal f64 Y -> pure INV_640, circular read) ===\n");
    for (size_t roff = 0; roff < N; roff++) {
        size_t pos = (roff + 10) % N;
        Yr[0] = 1.0f / (float)N;
        Yi[0] = ((pos & 1) ? -1.0f : 1.0f) / (float)N;
        for (size_t k = 1; k < N2; k++) {
            double ang = -2.0 * M_PI * (double)k * (double)pos / (double)N;
            Yr[k] = (float)(cos(ang) / (double)N);
            Yi[k] = (float)(sin(ang) / (double)N);
        }
        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
        double sp = 0, dot = 0;
        for (int n = 0; n < 512; n++) {
            if (n == 10) continue;
            double v = (double)out[(roff + n) % N];
            sp += v * v;
            dot += (double)ref512[n] * v;
        }
        double corr = (sp > 0) ? dot / sqrt(ss * sp) : 0.0;
        if (fabs(corr) > 0.25) {
            printf("  INV roff=%3zu (pos=%3zu): corr=%+.5f rms_p=%.3e\n", roff, pos, corr, sqrt(sp/511));
        }
    }

    printf("\n=== 3. Sweeping ALL roff=0..639 with INV_640 UNSCALED (scale 2 -> /2N after INV) ===\n");
    for (size_t roff = 0; roff < N; roff++) {
        size_t pos = (roff + 10) % N;
        Yr[0] = 2.0f;
        Yi[0] = (pos & 1) ? -2.0f : 2.0f;
        for (size_t k = 1; k < N2; k++) {
            double ang = -2.0 * M_PI * (double)k * (double)pos / (double)N;
            Yr[k] = (float)(2.0 * cos(ang));
            Yi[k] = (float)(2.0 * sin(ang));
        }
        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
        float inv2N = 1.0f / (float)(2 * N);
        vDSP_vsmul(out, 1, &inv2N, out, 1, N);
        double sp = 0, dot = 0;
        for (int n = 0; n < 512; n++) {
            if (n == 10) continue;
            double v = (double)out[(roff + n) % N];
            sp += v * v;
            dot += (double)ref512[n] * v;
        }
        double corr = (sp > 0) ? dot / sqrt(ss * sp) : 0.0;
        if (fabs(corr) > 0.25) {
            printf("  INV_scOut roff=%3zu (pos=%3zu): corr=%+.5f rms_p=%.3e\n", roff, pos, corr, sqrt(sp/511));
        }
    }

    /* 4. ALSO test: what if INV is FWD with conjugated input?! (Some FFT libraries do IFFT via conj(FWD(conj(Y)))!) */
    printf("\n=== 4. Sweeping ALL roff=0..639 with conj(FWD(conj(Y))) ===\n");
    for (size_t roff = 0; roff < N; roff++) {
        size_t pos = (roff + 10) % N;
        Yr[0] = 1.0f / (float)(2 * N);
        Yi[0] = ((pos & 1) ? -1.0f : 1.0f) / (float)(2 * N);
        for (size_t k = 1; k < N2; k++) {
            double ang = 2.0 * M_PI * (double)k * (double)pos / (double)N; /* conj! */
            Yr[k] = (float)(cos(ang) / (double)(2 * N));
            Yi[k] = (float)(sin(ang) / (double)(2 * N));
        }
        /* Wait: vDSP_DFT_zrop FWD is real->complex, can't take complex spectrum! Skip. */
        break;
    }

    fflush(stdout);
    free(tmp); free(out); free(xr); free(xi); free(Xr); free(Xi);
    free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
