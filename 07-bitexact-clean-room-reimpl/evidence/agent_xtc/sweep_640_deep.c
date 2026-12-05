/* Exhaustive N=640 vDSP_DFT_zrop test: all xoff, h_off, scaling, conjugate, vDSP_zvmul vs FMA vs non-FMA, f64 H! */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check(const char *tag, const float *ref, const float *pred, int *best_eq, double *best_corr) {
    int eq = 0;
    double ss = 0, sp = 0, dot = 0;
    float mx = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &ref[i], 4);
        memcpy(&ub, &pred[i], 4);
        if (ua == ub) eq++;
        float d = fabsf(ref[i] - pred[i]);
        if (d > mx) mx = d;
        if (i != 10) {
            ss += (double)ref[i] * (double)ref[i];
            sp += (double)pred[i] * (double)pred[i];
            dot += (double)ref[i] * (double)pred[i];
        }
    }
    double corr = (ss > 0 && sp > 0) ? dot / sqrt(ss * sp) : 0.0;
    if (eq > *best_eq || corr > *best_corr) {
        if (eq > *best_eq) *best_eq = eq;
        if (corr > *best_corr) *best_corr = corr;
    }
    if (eq >= 10 || corr > 0.35) {
        printf("  MATCH %-45s eq=%3d/512 mx=%.3e corr=%+.5f p0=%+.6e\n", tag, eq, mx, corr, pred[0]);
    }
}

void sweep_640_deep(const float *ref512) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup inv_ind = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);

    float *tmp = calloc(N, sizeof(float));
    float *out = calloc(N, sizeof(float));
    float *out512 = calloc(512, sizeof(float));
    float *hr = calloc(N2, sizeof(float)), *hi = calloc(N2, sizeof(float));
    float *Hr = calloc(N2, sizeof(float)), *Hi = calloc(N2, sizeof(float));
    float *xr = calloc(N2, sizeof(float)), *xi = calloc(N2, sizeof(float));
    float *Xr = calloc(N2, sizeof(float)), *Xi = calloc(N2, sizeof(float));
    float *Yr = calloc(N2, sizeof(float)), *Yi = calloc(N2, sizeof(float));
    float *yr = calloc(N2, sizeof(float)), *yi = calloc(N2, sizeof(float));

    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    int best_eq = 0; double best_corr = -1.0;

    /* Sweep xoff in {0, 128} and ALL h_off in 0..639 (step 1 for 0..32, plus multiples of 32, plus 640-128=512 etc.) */
    size_t xoffs[4] = {0, 128, 64, 96};
    for (int xi_idx = 0; xi_idx < 4; xi_idx++) {
        size_t xoff = xoffs[xi_idx];
        memset(tmp, 0, N * sizeof(float));
        tmp[xoff] = 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
        vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

        for (size_t hoff = 0; hoff < N; hoff++) {
            /* Only test hoff where (xoff + hoff + 10) % N is in valid read range */
            size_t roff = (xoff + hoff) % N;
            if (roff + 512 > N) continue;

            memset(tmp, 0, N * sizeof(float));
            tmp[(hoff + 10) % N] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
            vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);

            float inv4N = 1.0f / (float)(4 * N);
            vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2);
            vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);

            vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
            Yr[0] = Xr[0] * Hr[0];
            Yi[0] = Xi[0] * Hi[0];

            vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
            vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
            memcpy(out512, out + roff, 512 * sizeof(float));

            char tag[64];
            snprintf(tag, sizeof(tag), "xoff=%zu hoff=%zu roff=%zu scH", xoff, hoff, roff);
            check(tag, ref512, out512, &best_eq, &best_corr);
        }
    }

    /* Also test exact xoff=128, hoff=0, roff=128 with:
     * - analytical f64 H = 2*e^{-j 2pi k * 10 / 640} cast to f32
     * - vDSP_zvma, vDSP_zvmul(conj=-1), manual mul without FMA, manual mul with FMA
     * - inv_ind (separate setup)
     * - H computed with DFT_zropD (double precision)
     * - scaling factors split in different ways (e.g. 1/N on H, 1/4 on out; 1/(2N) on out, 0.5 on X; etc.)
     */
    printf("\n--- Detailed variations at xoff=128, hoff=0, roff=128 ---\n");
    memset(tmp, 0, N * sizeof(float)); tmp[128] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

    /* Variant A: analytical f64 H = exp(-j*2*pi*k*10/640) / (2*N) (so X*H has scale 2/(2N)=1/N -> inv gives 1.0) */
    for (int f64_h = 0; f64_h < 2; f64_h++) {
        if (f64_h == 0) {
            memset(tmp, 0, N * sizeof(float)); tmp[10] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
            vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
            float inv4N = 1.0f / (float)(4 * N);
            vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2);
            vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
        } else {
            double scale = 1.0 / (2.0 * (double)N);
            Hr[0] = (float)(1.0 * scale);
            Hi[0] = (float)(1.0 * scale); /* Nyquist (-1)^10 = +1 */
            for (size_t k = 1; k < N2; k++) {
                double ang = -2.0 * M_PI * (double)k * 10.0 / (double)N;
                Hr[k] = (float)(cos(ang) * scale);
                Hi[k] = (float)(sin(ang) * scale);
            }
        }
        for (int mul_m = 0; mul_m < 4; mul_m++) {
            if (mul_m == 0) {
                vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
                Yr[0] = Xr[0] * Hr[0]; Yi[0] = Xi[0] * Hi[0];
            } else if (mul_m == 1) {
                /* Conjugate B: need conj(H) -> flip Hi sign and use conjugate=-1 */
                for (size_t k = 1; k < N2; k++) {
                    Yr[k] = fmaf(Xr[k], Hr[k], -Xi[k] * Hi[k]);
                    Yi[k] = fmaf(Xr[k], Hi[k], Xi[k] * Hr[k]);
                }
                Yr[0] = Xr[0] * Hr[0]; Yi[0] = Xi[0] * Hi[0];
            } else if (mul_m == 2) {
                /* vDSP_zvma with zero C */
                float *zr = calloc(N2, sizeof(float)), *zi = calloc(N2, sizeof(float));
                DSPSplitComplex Zs = {zr, zi};
                vDSP_zvma(&Xs, 1, &Hs, 1, &Zs, 1, &Ys, 1, N2);
                Yr[0] = Xr[0] * Hr[0]; Yi[0] = Xi[0] * Hi[0];
                free(zr); free(zi);
            } else {
                /* What if bin 0 was NOT fixed after vDSP_zvmul? */
                vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
            }
            vDSP_DFT_Execute(inv_ind, Yr, Yi, yr, yi);
            vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
            memcpy(out512, out + 128, 512 * sizeof(float));
            char tag[64];
            snprintf(tag, sizeof(tag), "f64H=%d mul=%d inv_ind", f64_h, mul_m);
            double ss=0, sp=0, dot=0; int eq=0; float mx=0;
            for (int i=0;i<512;i++){
                uint32_t ua,ub; memcpy(&ua,&ref512[i],4); memcpy(&ub,&out512[i],4);
                if(ua==ub) eq++;
                float d=fabsf(ref512[i]-out512[i]); if(d>mx) mx=d;
                if(i!=10){ ss+=ref512[i]*ref512[i]; sp+=out512[i]*out512[i]; dot+=ref512[i]*out512[i]; }
            }
            printf("  %-25s eq=%3d/512 mx=%.3e corr=%+.5f p0=%+.6e\n", tag, eq, mx, dot/sqrt(ss*sp), out512[0]);
        }
    }

    printf("Best overall from hoff sweep: eq=%d/512, corr=%+.5f\n", best_eq, best_corr);

    free(tmp); free(out); free(out512);
    free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi);
    free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv_ind);
    vDSP_DFT_DestroySetup(inv);
    vDSP_DFT_DestroySetup(fwd);
}
