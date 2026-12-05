/* Inspect why xoff=128, hoff=512, roff=0 got corr=+0.38169, and test BOTH DFT_zrop and ALL other Accelerate FFT/DFT/convolver ideas! */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void stats(const char *tag, const float *ref, const float *pred) {
    int eq = 0;
    double ss = 0, sp = 0, dot = 0, sd = 0;
    float mx = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &pred[i], 4);
        if (ua == ub) eq++;
        float d = fabsf(ref[i] - pred[i]); if (d > mx) mx = d;
        if (i != 10) {
            ss += (double)ref[i]*ref[i];
            sp += (double)pred[i]*pred[i];
            dot += (double)ref[i]*pred[i];
            sd += (double)(ref[i]-pred[i])*(ref[i]-pred[i]);
        }
    }
    printf("  %-45s eq=%3d mx=%.3e rms_r=%.3e rms_p=%.3e rms_d=%.3e corr=%+.5f\n",
           tag, eq, mx, sqrt(ss/511), sqrt(sp/511), sqrt(sd/511), dot/sqrt(ss*sp));
}

void diagnose_640(const float *ref512) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);

    float *tmp = calloc(N, sizeof(float)), *out = calloc(N, sizeof(float));
    float *hr = calloc(N2, sizeof(float)), *hi = calloc(N2, sizeof(float));
    float *Hr = calloc(N2, sizeof(float)), *Hi = calloc(N2, sizeof(float));
    float *xr = calloc(N2, sizeof(float)), *xi = calloc(N2, sizeof(float));
    float *Xr = calloc(N2, sizeof(float)), *Xi = calloc(N2, sizeof(float));
    float *Yr = calloc(N2, sizeof(float)), *Yi = calloc(N2, sizeof(float));
    float *yr = calloc(N2, sizeof(float)), *yi = calloc(N2, sizeof(float));
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};

    /* Check xoff=128, hoff=512, roff=0 (exact code from sweep_640_deep) */
    memset(tmp, 0, N*sizeof(float)); tmp[128] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

    memset(tmp, 0, N*sizeof(float)); tmp[522] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);

    float inv4N = 1.0f / (float)(4 * N);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2);
    vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);

    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    stats("xoff=128 hoff=512 roff=0 scH", ref512, out);

    /* WAIT: what if h is NOT at 522, what if we check ALL xoff in 0..639 (circular!) with hoff=(640-xoff)%640 (so roff=0) and hoff=0 (so roff=xoff)? */
    printf("\n--- Testing ALL circular xoff (step 16) with roff=0 ---\n");
    for (size_t xoff = 0; xoff < N; xoff += 16) {
        size_t hoff = (N - xoff) % N;
        memset(tmp, 0, N*sizeof(float)); tmp[xoff] = 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
        vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

        memset(tmp, 0, N*sizeof(float)); tmp[(hoff + 10) % N] = 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
        vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
        vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2);
        vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);

        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
        Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);

        double ss=0, sp=0, dot=0;
        for (int i=0;i<512;i++) if(i!=10){ ss+=ref512[i]*ref512[i]; sp+=out[i]*out[i]; dot+=ref512[i]*out[i]; }
        double corr = dot/sqrt(ss*sp);
        if (fabs(corr) > 0.20) {
            char tag[64]; snprintf(tag, sizeof(tag), "circ xoff=%zu hoff=%zu roff=0", xoff, hoff);
            stats(tag, ref512, out);
        }
    }

    /* WAIT: what about ZERO-PADDED x (512 samples at xoff=0), and check ALL roff where (xoff+hoff)%N == roff?
     * Even better: what if XTC uses vDSP_DFT_zrop(N=640) where H is stored WITHOUT vDSP_vsmul(inv4N),
     * OR what if XTC uses vDSP_vsmul(0.5) on X and H?
     * Wait: what if we test EXACTLY:
     *   (1) Y = IFFT(FFT(x) * H) where H is exact 1.0 (ideal delta at 10) with ZERO roundoff in H, vs
     *   (2) X is ideal (ZERO roundoff in X), only H and IFFT have roundoff, vs
     *   (3) ONLY IFFT has roundoff (both X and H are ideal f64 -> Y = f64 -> cast to f32 -> IFFT)!
     * That decomposes which of the 3 stages (FWD(X), FWD(H), INV(Y)) produces the correlation!!
     */
    printf("\n--- Decomposing which stage matches ref512 (xoff=128, hoff=512, roff=0) ---\n");
    /* Pure INV(Y) only: Y[k] = 2 * e^{-j 2pi k * 10 / 640} / (2*N) -> wait: INV(2*e^{-j2pik*10/N}) / (2N) = delta[10] */
    Yr[0] = 1.0f / (float)N; Yi[0] = 1.0f / (float)N;
    for (size_t k = 1; k < N2; k++) {
        double ang = -2.0 * M_PI * (double)k * 10.0 / (double)N;
        Yr[k] = (float)(cos(ang) / (double)N);
        Yi[k] = (float)(sin(ang) / (double)N);
    }
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    stats("PURE INV_640(ideal delta[10]) roff=0", ref512, out);

    /* Pure INV_640(ideal delta[138]) roff=128 */
    Yr[0] = 1.0f / (float)N; Yi[0] = 1.0f / (float)N;
    for (size_t k = 1; k < N2; k++) {
        double ang = -2.0 * M_PI * (double)k * 138.0 / (double)N;
        Yr[k] = (float)(cos(ang) / (double)N);
        Yi[k] = (float)(sin(ang) / (double)N);
    }
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    stats("PURE INV_640(ideal delta[138]) roff=128", ref512, out + 128);

    /* Pure INV_640(ideal delta[10]) scaled after INV */
    Yr[0] = 2.0f; Yi[0] = 2.0f;
    for (size_t k = 1; k < N2; k++) {
        double ang = -2.0 * M_PI * (double)k * 10.0 / (double)N;
        Yr[k] = (float)(2.0 * cos(ang));
        Yi[k] = (float)(2.0 * sin(ang));
    }
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    float inv2N = 1.0f / (float)(2 * N);
    vDSP_vsmul(out, 1, &inv2N, out, 1, N);
    stats("PURE INV_640(ideal 2*delta[10])/2N roff=0", ref512, out);

    /* Pure FWD_640(delta[128]) * ideal_f64_H(522) -> ideal f64 IDFT */
    memset(tmp, 0, N*sizeof(float)); tmp[128] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    for (int n = 0; n < 512; n++) {
        double acc = 0.5 * (double)Xr[0] + 0.5 * (double)Xi[0] * ((n & 1) ? -1.0 : 1.0);
        for (size_t k = 1; k < N2; k++) {
            double ang = 2.0 * M_PI * (double)k * (double)(n - 10 - 128) / (double)N;
            /* X[k] ≈ 2 e^{-j 2pi k 128 / N}, multiply by e^{j 2pi k (n-10)/N} / (2N) */
            double a2 = 2.0 * M_PI * (double)k * (double)(n - 10) / (double)N;
            /* wait: H[k] = e^{-j 2pi k 522 / N} = e^{+j 2pi k (128-10)/N} */
            double ah = 2.0 * M_PI * (double)k * (double)(n + 128 - 10) / (double)N;
            acc += (double)Xr[k] * cos(ah) - (double)Xi[k] * sin(ah);
        }
        out[n] = (float)(acc / (double)N);
    }
    stats("PURE FWD_640(delta[128]) + ideal_H + ideal_INV", ref512, out);

    fflush(stdout);
    free(tmp); free(out);
    free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi);
    free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
