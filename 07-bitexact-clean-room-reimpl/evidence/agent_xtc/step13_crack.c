/* Step 13: Crack 512/512 exact match on N=640 vDSP_DFT_zrop (xoff=128, hoff=512, roff=0) with 64-byte alignment! */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL;
    posix_memalign(&p, 64, ((n * sizeof(float) + 63) & ~63ULL));
    memset(p, 0, ((n * sizeof(float) + 63) & ~63ULL));
    return (float *)p;
}

static void eval(const char *tag, const float *ref, const float *pred, int target) {
    int eq = 0, max_ulp = 0;
    double ss = 0, sp = 0, dot = 0, sd = 0;
    float mx = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &pred[i], 4);
        if (ua == ub) eq++;
        else if ((ua >> 31) == (ub >> 31)) {
            int u = abs((int)ua - (int)ub);
            if (u > max_ulp) max_ulp = u;
        }
        float d = fabsf(ref[i] - pred[i]); if (d > mx) mx = d;
        if (i != target) {
            ss += (double)ref[i]*ref[i];
            sp += (double)pred[i]*pred[i];
            dot += (double)ref[i]*pred[i];
            sd += (double)(ref[i]-pred[i])*(ref[i]-pred[i]);
        }
    }
    double corr = (ss > 0 && sp > 0) ? dot / sqrt(ss * sp) : 0.0;
    printf("  %-50s eq=%3d/512 mx=%.3e rms_d=%.3e corr=%+.6f\n", tag, eq, mx, sqrt(sd/511), corr);
}

void crack_640(const float *ref512, int sh) {
    const size_t N = 640, N2 = 320;
    int target = sh + 10;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);

    float *tmp = a64(N), *out = a64(N);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    float *zr = a64(N2), *zi = a64(N2);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi}, Zs={zr,zi};

    float inv4N = 1.0f / (float)(4 * N);
    float inv2N = 1.0f / (float)(2 * N);
    float invN  = 1.0f / (float)N;
    float half  = 0.5f;

    /* Prepare X */
    memset(tmp, 0, N*sizeof(float)); tmp[128 + sh] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

    /* Variant 1: baseline scH(1/4N), zvmul(X, H) */
    memset(tmp, 0, N*sizeof(float)); tmp[522] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    eval("1. baseline scH(1/4N) zvmul(X,H)", ref512, out, target);

    /* Variant 2: zvmul(H, X) swapped order */
    vDSP_zvmul(&Hs, 1, &Xs, 1, &Ys, 1, N2, 1); Yr[0]=Hr[0]*Xr[0]; Yi[0]=Hi[0]*Xi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    eval("2. scH(1/4N) zvmul(H,X)", ref512, out, target);

    /* Variant 3: scale h BEFORE FWD(h): tmp[522] = 1/(4*N) */
    memset(tmp, 0, N*sizeof(float)); tmp[522] = inv4N;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    eval("3. h_pre=1/(4N) zvmul(X,H)", ref512, out, target);

    /* Variant 4: scale Y by 1/(4*N) AFTER zvmul, BEFORE INV */
    memset(tmp, 0, N*sizeof(float)); tmp[522] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_vsmul(Yr, 1, &inv4N, Yr, 1, N2); vDSP_vsmul(Yi, 1, &inv4N, Yi, 1, N2);
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    eval("4. scY(1/4N) before INV", ref512, out, target);

    /* Variant 5: IN-PLACE fwd and inv! (xr==Xr, Yr==yr) */
    memset(tmp, 0, N*sizeof(float)); tmp[522] = inv4N;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &Hs, 1, N2);
    vDSP_DFT_Execute(fwd, Hr, Hi, Hr, Hi);
    memset(tmp, 0, N*sizeof(float)); tmp[128 + sh] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &Xs, 1, N2);
    vDSP_DFT_Execute(fwd, Xr, Xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, Yr, Yi);
    vDSP_ztoc(&Ys, 1, (DSPComplex *)out, 2, N2);
    eval("5. IN-PLACE fwd+inv h_pre=1/(4N)", ref512, out, target);

    /* Variant 6: IN-PLACE fwd+inv, scH after FWD */
    memset(tmp, 0, N*sizeof(float)); tmp[522] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &Hs, 1, N2);
    vDSP_DFT_Execute(fwd, Hr, Hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    memset(tmp, 0, N*sizeof(float)); tmp[128 + sh] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &Xs, 1, N2);
    vDSP_DFT_Execute(fwd, Xr, Xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, Yr, Yi);
    vDSP_ztoc(&Ys, 1, (DSPComplex *)out, 2, N2);
    eval("6. IN-PLACE fwd+inv scH(1/4N)", ref512, out, target);

    /* Variant 7: vDSP_zvma with zero accumulator (scH=1/4N) */
    memset(tmp, 0, N*sizeof(float)); tmp[128 + sh] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    memset(tmp, 0, N*sizeof(float)); tmp[522] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    memset(zr, 0, N2*sizeof(float)); memset(zi, 0, N2*sizeof(float));
    vDSP_zvma(&Xs, 1, &Hs, 1, &Zs, 1, &Ys, 1, N2); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    eval("7. scH(1/4N) vDSP_zvma(X,H,0)", ref512, out, target);

    /* Variant 8: vDSP_zvcmul? No, test scalar FMA complex mul! */
    for (size_t k = 1; k < N2; k++) {
        Yr[k] = fmaf(Xr[k], Hr[k], -Xi[k] * Hi[k]);
        Yi[k] = fmaf(Xr[k], Hi[k],  Xi[k] * Hr[k]);
    }
    Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    eval("8. scH(1/4N) fmaf(X,H)", ref512, out, target);

    /* Variant 9: What if X and H are BOTH scaled by 0.5 (standard Apple vDSP real FFT normalization!),
     * and INV is scaled by 1/N (or H scaled by 0.5/N)? */
    memset(tmp, 0, N*sizeof(float)); tmp[128 + sh] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    vDSP_vsmul(Xr, 1, &half, Xr, 1, N2); vDSP_vsmul(Xi, 1, &half, Xi, 1, N2);
    memset(tmp, 0, N*sizeof(float)); tmp[522] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv2N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv2N, Hi, 1, N2);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    eval("9. X*0.5, H/(2N), zvmul", ref512, out, target);

    /* Variant 10: What if h is placed at 512..607, wait: what if h is placed at 0..95,
     * and H is multiplied by e^{+j2pik*128/640}? Already tested.
     * WHAT IF: h_rev is placed at 0..127 (h_rev[128-1-k] = h[k] or h_rev[128-k] = h[k]) and vDSP_zvmul(H, X, -1)? */
    memset(tmp, 0, N*sizeof(float)); tmp[128 + sh] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    memset(tmp, 0, N*sizeof(float)); tmp[118] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    vDSP_zvmul(&Hs, 1, &Xs, 1, &Ys, 1, N2, -1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    eval("10. h_rev[118] scH(1/4N) zvmul(H,X,-1)", ref512, out, target);

    /* Variant 11: What if h_rev[118] has h_pre = 1/(4N)? */
    memset(tmp, 0, N*sizeof(float)); tmp[118] = inv4N;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_zvmul(&Hs, 1, &Xs, 1, &Ys, 1, N2, -1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    eval("11. h_rev[118] h_pre=1/(4N) zvmul(H,X,-1)", ref512, out, target);

    /* Variant 12: What if h is at 522, X*H is computed via vDSP_zvmul, and scale is 1/N on H, 0.25 on out (or 1/(2N) on H, 0.5 on X)?
     * Wait: what if scale is 1/sqrt(4N) on H and 1/sqrt(4N) on out? Let's test! */
    float isq = 1.0f / sqrtf((float)(4 * N));
    memset(tmp, 0, N*sizeof(float)); tmp[522] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &isq, Hr, 1, N2); vDSP_vsmul(Hi, 1, &isq, Hi, 1, N2);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    vDSP_vsmul(out, 1, &isq, out, 1, 512);
    eval("12. H/sqrt(4N), out/sqrt(4N)", ref512, out, target);

    /* Variant 13: What if H is computed with vDSP_DFT_zropD (f64) and cast to f32?! */
    vDSP_DFT_SetupD fwdd = vDSP_DFT_zrop_CreateSetupD(NULL, N, vDSP_DFT_FORWARD);
    double *dhr = calloc(N2, sizeof(double)), *dhi = calloc(N2, sizeof(double));
    double *dHr = calloc(N2, sizeof(double)), *dHi = calloc(N2, sizeof(double));
    double *dtmp = calloc(N, sizeof(double));
    dtmp[522] = 1.0;
    DSPDoubleSplitComplex dhs = {dhr, dhi};
    vDSP_ctozD((const DSPDoubleComplex *)dtmp, 2, &dhs, 1, N2);
    vDSP_DFT_ExecuteD(fwdd, dhr, dhi, dHr, dHi);
    for (size_t k = 0; k < N2; k++) {
        Hr[k] = (float)(dHr[k] / (4.0 * (double)N));
        Hi[k] = (float)(dHi[k] / (4.0 * (double)N));
    }
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    eval("13. H via DFT_zropD /(4N) -> f32", ref512, out, target);
    vDSP_DFT_DestroySetupD(fwdd);
    free(dhr); free(dhi); free(dHr); free(dHi); free(dtmp);

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
    free(tmp); free(out); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi); free(zr); free(zi);
}
