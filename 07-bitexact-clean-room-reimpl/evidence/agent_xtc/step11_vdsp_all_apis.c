/* Test ALL vDSP DFT APIs at N=640 (zrop, zop, Interleaved, in-place, out-of-place, conjugate, all offsets) */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_match(const char *name, const float *ref, const float *pred, size_t n) {
    int eq = 0;
    float mx = 0.0f;
    double ss = 0.0, sd = 0.0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &ref[i], 4);
        memcpy(&ub, &pred[i], 4);
        if (ua == ub) eq++;
        float d = fabsf(ref[i] - pred[i]);
        if (d > mx) mx = d;
        /* correlate error (exclude i=10) */
        if (i != 10) {
            ss += (double)ref[i] * (double)ref[i];
            sd += (double)(ref[i] - pred[i]) * (double)(ref[i] - pred[i]);
        }
    }
    /* Also check correlation of error signal! */
    double dot = 0.0, sp = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (i != 10) {
            dot += (double)ref[i] * (double)pred[i];
            sp += (double)pred[i] * (double)pred[i];
        }
    }
    double corr = (ss > 0 && sp > 0) ? dot / sqrt(ss * sp) : 0.0;
    printf("  %-42s eq=%3d/512 mx=%.3e corr=%+.5f p[0]=%+.6e p[1]=%+.6e\n",
           name, eq, mx, corr, pred[0], pred[1]);
}

void test_all_640(const float *ref512) {
    const size_t N = 640;
    const size_t N2 = N / 2;
    float *tmp = calloc(N, sizeof(float));
    float *out = calloc(N, sizeof(float));
    float *out512 = calloc(512, sizeof(float));

    /* 1. vDSP_DFT_zrop (out-of-place and in-place) at xoff=0 and xoff=128 */
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);

    float *hr = calloc(N2, sizeof(float)), *hi = calloc(N2, sizeof(float));
    float *Hr = calloc(N2, sizeof(float)), *Hi = calloc(N2, sizeof(float));
    float *xr = calloc(N2, sizeof(float)), *xi = calloc(N2, sizeof(float));
    float *Xr = calloc(N2, sizeof(float)), *Xi = calloc(N2, sizeof(float));
    float *Yr = calloc(N2, sizeof(float)), *Yi = calloc(N2, sizeof(float));
    float *yr = calloc(N2, sizeof(float)), *yi = calloc(N2, sizeof(float));

    size_t offs[3] = {0, 128, 96};
    for (int oi = 0; oi < 3; oi++) {
        size_t xoff = offs[oi];
        /* h at 10 */
        memset(tmp, 0, N * sizeof(float));
        tmp[10] = 1.0f;
        DSPSplitComplex hs = {hr, hi}, Hs = {Hr, Hi}, xs = {xr, xi}, Xs = {Xr, Xi}, Ys = {Yr, Yi}, ys = {yr, yi};
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
        vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);

        memset(tmp, 0, N * sizeof(float));
        tmp[xoff] = 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
        vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

        /* Scale H by 1/(4N) */
        float inv4N = 1.0f / (float)(4 * N);
        vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2);
        vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);

        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
        Yr[0] = Xr[0] * Hr[0];
        Yi[0] = Xi[0] * Hi[0];

        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
        memcpy(out512, out + xoff, 512 * sizeof(float));
        char buf[64];
        snprintf(buf, sizeof(buf), "zrop N=640 xoff=%zu scH", xoff);
        print_match(buf, ref512, out512, 512);

        /* Also check: what if H was NOT scaled, scale after IFFT */
        memset(tmp, 0, N * sizeof(float)); tmp[10] = 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
        vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
        Yr[0] = Xr[0] * Hr[0];
        Yi[0] = Xi[0] * Hi[0];
        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
        vDSP_vsmul(out + xoff, 1, &inv4N, out512, 1, 512);
        snprintf(buf, sizeof(buf), "zrop N=640 xoff=%zu scOut", xoff);
        print_match(buf, ref512, out512, 512);

        /* Check IN-PLACE vDSP_DFT_Execute */
        memcpy(Yr, Xr, N2 * sizeof(float));
        memcpy(Yi, Xi, N2 * sizeof(float));
        vDSP_zvmul(&Ys, 1, &Hs, 1, &Ys, 1, N2, 1);
        Yr[0] = Xr[0] * Hr[0];
        Yi[0] = Xi[0] * Hi[0];
        vDSP_DFT_Execute(inv, Yr, Yi, Yr, Yi);
        vDSP_ztoc(&Ys, 1, (DSPComplex *)out, 2, N2);
        vDSP_vsmul(out + xoff, 1, &inv4N, out512, 1, 512);
        snprintf(buf, sizeof(buf), "zrop N=640 xoff=%zu scOut inplace", xoff);
        print_match(buf, ref512, out512, 512);
    }

    /* 2. Check vDSP_DFT_zrop where H is computed as analytical e^{-j 2pi k * 10 / N} or FFT of h_rev! */
    /* Wait: what about vDSP_DFT_Interleaved? */
    vDSP_DFT_Interleaved_Setup ifwd = vDSP_DFT_Interleaved_CreateSetup(NULL, N, vDSP_DFT_FORWARD, vDSP_DFT_Interleaved_RealtoComplex);
    vDSP_DFT_Interleaved_Setup iinv = vDSP_DFT_Interleaved_CreateSetup(ifwd, N, vDSP_DFT_INVERSE, vDSP_DFT_Interleaved_RealtoComplex);
    if (ifwd && iinv) {
        DSPComplex *cH = calloc(N2, sizeof(DSPComplex));
        DSPComplex *cX = calloc(N2, sizeof(DSPComplex));
        DSPComplex *cY = calloc(N2, sizeof(DSPComplex));
        for (int oi = 0; oi < 2; oi++) {
            size_t xoff = offs[oi];
            memset(tmp, 0, N * sizeof(float)); tmp[10] = 1.0f;
            vDSP_DFT_Interleaved_Execute(ifwd, (const DSPComplex *)tmp, cH);
            memset(tmp, 0, N * sizeof(float)); tmp[xoff] = 1.0f;
            vDSP_DFT_Interleaved_Execute(ifwd, (const DSPComplex *)tmp, cX);
            float inv4N = 1.0f / (float)(4 * N);
            cY[0].real = cX[0].real * cH[0].real;
            cY[0].imag = cX[0].imag * cH[0].imag;
            for (size_t k = 1; k < N2; k++) {
                cY[k].real = cX[k].real * cH[k].real - cX[k].imag * cH[k].imag;
                cY[k].imag = cX[k].real * cH[k].imag + cX[k].imag * cH[k].real;
            }
            vDSP_DFT_Interleaved_Execute(iinv, cY, (DSPComplex *)out);
            vDSP_vsmul(out + xoff, 1, &inv4N, out512, 1, 512);
            char buf[64];
            snprintf(buf, sizeof(buf), "Interleaved_R2C N=640 xoff=%zu", xoff);
            print_match(buf, ref512, out512, 512);
        }
        free(cH); free(cX); free(cY);
        vDSP_DFT_Interleaved_DestroySetup(iinv);
        vDSP_DFT_Interleaved_DestroySetup(ifwd);
    }

    /* 3. Also test N=1024 vDSP_fft_zrip and vDSP_DFT_zrop at xoff=128 and xoff=512! */
    for (int api = 0; api < 2; api++) {
        size_t M = 1024, M2 = 512;
        float *mtmp = calloc(M, sizeof(float)), *mout = calloc(M, sizeof(float));
        float *mhr = calloc(M2, sizeof(float)), *mhi = calloc(M2, sizeof(float));
        float *mHr = calloc(M2, sizeof(float)), *mHi = calloc(M2, sizeof(float));
        float *mxr = calloc(M2, sizeof(float)), *mxi = calloc(M2, sizeof(float));
        float *mXr = calloc(M2, sizeof(float)), *mXi = calloc(M2, sizeof(float));
        float *mYr = calloc(M2, sizeof(float)), *mYi = calloc(M2, sizeof(float));
        float *myr = calloc(M2, sizeof(float)), *myi = calloc(M2, sizeof(float));
        FFTSetup fset = vDSP_create_fftsetup(10, FFT_RADIX2);
        vDSP_DFT_Setup dfwd = vDSP_DFT_zrop_CreateSetup(NULL, M, vDSP_DFT_FORWARD);
        vDSP_DFT_Setup dinv = vDSP_DFT_zrop_CreateSetup(dfwd, M, vDSP_DFT_INVERSE);

        size_t moffs[3] = {0, 128, 512};
        for (int oi = 0; oi < 3; oi++) {
            size_t xoff = moffs[oi];
            memset(mtmp, 0, M * sizeof(float)); mtmp[10] = 1.0f;
            DSPSplitComplex hs={mhr,mhi}, Hs={mHr,mHi}, xs={mxr,mxi}, Xs={mXr,mXi}, Ys={mYr,mYi}, ys={myr,myi};
            if (api == 0) {
                vDSP_ctoz((const DSPComplex *)mtmp, 2, &Hs, 1, M2);
                vDSP_fft_zrip(fset, &Hs, 1, 10, FFT_FORWARD);
                memset(mtmp, 0, M * sizeof(float)); mtmp[xoff] = 1.0f;
                vDSP_ctoz((const DSPComplex *)mtmp, 2, &Xs, 1, M2);
                vDSP_fft_zrip(fset, &Xs, 1, 10, FFT_FORWARD);
                vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, M2, 1);
                mYr[0] = mXr[0] * mHr[0]; mYi[0] = mXi[0] * mHi[0];
                vDSP_fft_zrip(fset, &Ys, 1, 10, FFT_INVERSE);
                vDSP_ztoc(&Ys, 1, (DSPComplex *)mout, 2, M2);
            } else {
                vDSP_ctoz((const DSPComplex *)mtmp, 2, &hs, 1, M2);
                vDSP_DFT_Execute(dfwd, mhr, mhi, mHr, mHi);
                memset(mtmp, 0, M * sizeof(float)); mtmp[xoff] = 1.0f;
                vDSP_ctoz((const DSPComplex *)mtmp, 2, &xs, 1, M2);
                vDSP_DFT_Execute(dfwd, mxr, mxi, mXr, mXi);
                vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, M2, 1);
                mYr[0] = mXr[0] * mHr[0]; mYi[0] = mXi[0] * mHi[0];
                vDSP_DFT_Execute(dinv, mYr, mYi, myr, myi);
                vDSP_ztoc(&ys, 1, (DSPComplex *)mout, 2, M2);
            }
            float inv4M = 1.0f / (float)(4 * M);
            vDSP_vsmul(mout + xoff, 1, &inv4M, out512, 1, 512);
            char buf[64];
            snprintf(buf, sizeof(buf), "%s N=1024 xoff=%zu", api == 0 ? "fft_zrip" : "DFT_zrop", xoff);
            print_match(buf, ref512, out512, 512);
        }
        vDSP_destroy_fftsetup(fset);
        vDSP_DFT_DestroySetup(dinv); vDSP_DFT_DestroySetup(dfwd);
        free(mtmp); free(mout); free(mhr); free(mhi); free(mHr); free(mHi);
        free(mxr); free(mxi); free(mXr); free(mXi); free(mYr); free(mYi); free(myr); free(myi);
    }

    free(tmp); free(out); free(out512);
    free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi);
    free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
