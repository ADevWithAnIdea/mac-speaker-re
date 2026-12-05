/* Test ALL variants at N=640, xoff=128, hoff=512 (and conj h_rev at 128-k), roff=0! */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void report(const char *tag, const float *ref, const float *pred) {
    int eq = 0, max_ulp = 0;
    double ss = 0, sp = 0, dot = 0;
    float mx = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &ref[i], 4);
        memcpy(&ub, &pred[i], 4);
        if (ua == ub) eq++;
        else if ((ua >> 31) == (ub >> 31)) {
            int u = abs((int)ua - (int)ub);
            if (u > max_ulp) max_ulp = u;
        }
        float d = fabsf(ref[i] - pred[i]);
        if (d > mx) mx = d;
        if (i != 10) {
            ss += (double)ref[i] * (double)ref[i];
            sp += (double)pred[i] * (double)pred[i];
            dot += (double)ref[i] * (double)pred[i];
        }
    }
    double corr = (ss > 0 && sp > 0) ? dot / sqrt(ss * sp) : 0.0;
    printf("  %-52s eq=%3d/512 mx=%.3e corr=%+.6f p0=%+.9e\n", tag, eq, mx, corr, pred[0]);
}

void test_hoff512(const float *ref512) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv_sh = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup inv_ind = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);

    float *tmp = calloc(N, sizeof(float));
    float *out = calloc(N, sizeof(float));
    float *hr = calloc(N2, sizeof(float)), *hi = calloc(N2, sizeof(float));
    float *Hr = calloc(N2, sizeof(float)), *Hi = calloc(N2, sizeof(float));
    float *xr = calloc(N2, sizeof(float)), *xi = calloc(N2, sizeof(float));
    float *Xr = calloc(N2, sizeof(float)), *Xi = calloc(N2, sizeof(float));
    float *Yr = calloc(N2, sizeof(float)), *Yi = calloc(N2, sizeof(float));
    float *yr = calloc(N2, sizeof(float)), *yi = calloc(N2, sizeof(float));
    float *zr = calloc(N2, sizeof(float)), *zi = calloc(N2, sizeof(float));

    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi}, Zs={zr,zi};

    /* Forward X at xoff=128 */
    memset(tmp, 0, N * sizeof(float)); tmp[128] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

    /* Test H construction modes:
     *   hmode 0: h at 522 (512 + 10), conj = +1
     *   hmode 1: h_rev at 118 (128 - 10), conj = -1 (vDSP_zvmul with A=H, B=X, conj=-1!)
     *   hmode 2: h_rev at 118 (128 - 10), manual conj(H)*X
     *   hmode 3: h at 10, phase-shifted by e^{+j*2pi*k*128/640}
     *   hmode 4: analytical f64 H = 2*e^{-j*2pi*k*522/640}
     */
    for (int hmode = 0; hmode < 5; hmode++) {
        for (int sc = 0; sc < 4; sc++) {
            /* sc=0: scale H by 1/(4N), out unscaled
             * sc=1: H unscaled, scale out by 1/(4N)
             * sc=2: scale H by 1/(2N), scale X by 0.5 (or scale out by 0.5)
             * sc=3: scale H by 1/N, scale out by 0.25
             */
            if (hmode == 0) {
                memset(tmp, 0, N * sizeof(float)); tmp[522] = 1.0f;
                vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
                vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
            } else if (hmode == 1 || hmode == 2) {
                memset(tmp, 0, N * sizeof(float)); tmp[118] = 1.0f;
                vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
                vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
            } else if (hmode == 3) {
                memset(tmp, 0, N * sizeof(float)); tmp[10] = 1.0f;
                vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
                vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
                for (size_t k = 1; k < N2; k++) {
                    double ang = 2.0 * M_PI * (double)k * 128.0 / (double)N;
                    float c = (float)cos(ang), s = (float)sin(ang);
                    float r = Hr[k], im = Hi[k];
                    Hr[k] = r * c - im * s;
                    Hi[k] = r * s + im * c;
                }
            } else {
                Hr[0] = 2.0f; Hi[0] = 2.0f;
                for (size_t k = 1; k < N2; k++) {
                    double ang = -2.0 * M_PI * (double)k * 522.0 / (double)N;
                    Hr[k] = (float)(2.0 * cos(ang));
                    Hi[k] = (float)(2.0 * sin(ang));
                }
            }

            float inv4N = 1.0f / (float)(4 * N);
            float inv2N = 1.0f / (float)(2 * N);
            float invN  = 1.0f / (float)N;
            float half  = 0.5f;
            float qtr   = 0.25f;

            if (sc == 0) { vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2); }
            else if (sc == 2) { vDSP_vsmul(Hr, 1, &inv2N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv2N, Hi, 1, N2); }
            else if (sc == 3) { vDSP_vsmul(Hr, 1, &invN, Hr, 1, N2); vDSP_vsmul(Hi, 1, &invN, Hi, 1, N2); }

            for (int mul_m = 0; mul_m < 3; mul_m++) {
                /* mul_m=0: vDSP_zvmul, mul_m=1: vDSP_zvma(0), mul_m=2: scalar loop */
                if (hmode == 1) {
                    /* vDSP_zvmul(A, B, C, N, -1) computes conj(A) * B ! */
                    if (mul_m == 0) vDSP_zvmul(&Hs, 1, &Xs, 1, &Ys, 1, N2, -1);
                    else if (mul_m == 1) continue;
                    else {
                        for (size_t k = 1; k < N2; k++) {
                            Yr[k] = Hr[k] * Xr[k] + Hi[k] * Xi[k];
                            Yi[k] = Hr[k] * Xi[k] - Hi[k] * Xr[k];
                        }
                    }
                } else if (hmode == 2) {
                    if (mul_m != 0) continue;
                    /* Flip Hi sign then vDSP_zvmul(+1) */
                    for (size_t k = 1; k < N2; k++) Hi[k] = -Hi[k];
                    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
                } else {
                    if (mul_m == 0) vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
                    else if (mul_m == 1) vDSP_zvma(&Xs, 1, &Hs, 1, &Zs, 1, &Ys, 1, N2);
                    else {
                        for (size_t k = 1; k < N2; k++) {
                            Yr[k] = Xr[k] * Hr[k] - Xi[k] * Hi[k];
                            Yi[k] = Xr[k] * Hi[k] + Xi[k] * Hr[k];
                        }
                    }
                }
                Yr[0] = Xr[0] * Hr[0];
                Yi[0] = Xi[0] * Hi[0];

                for (int which_inv = 0; which_inv < 2; which_inv++) {
                    vDSP_DFT_Execute(which_inv ? inv_ind : inv_sh, Yr, Yi, yr, yi);
                    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
                    if (sc == 1) vDSP_vsmul(out, 1, &inv4N, out, 1, 512);
                    else if (sc == 2) vDSP_vsmul(out, 1, &half, out, 1, 512);
                    else if (sc == 3) vDSP_vsmul(out, 1, &qtr, out, 1, 512);

                    double ss=0, sp=0, dot=0;
                    int eq=0;
                    for (int i=0;i<512;i++){
                        uint32_t ua,ub; memcpy(&ua,&ref512[i],4); memcpy(&ub,&out[i],4);
                        if(ua==ub) eq++;
                        if(i!=10){ ss+=ref512[i]*ref512[i]; sp+=out[i]*out[i]; dot+=ref512[i]*out[i]; }
                    }
                    double corr = dot / sqrt(ss * sp);
                    if (eq > 3 || corr > 0.25) {
                        char tag[64];
                        snprintf(tag, sizeof(tag), "hm=%d sc=%d mul=%d inv=%d", hmode, sc, mul_m, which_inv);
                        report(tag, ref512, out);
                    }
                }
            }
        }
    }

    free(tmp); free(out);
    free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi);
    free(Yr); free(Yi); free(yr); free(yi); free(zr); free(zi);
    vDSP_DFT_DestroySetup(inv_ind);
    vDSP_DFT_DestroySetup(inv_sh);
    fflush(stdout); vDSP_DFT_DestroySetup(fwd);
}
