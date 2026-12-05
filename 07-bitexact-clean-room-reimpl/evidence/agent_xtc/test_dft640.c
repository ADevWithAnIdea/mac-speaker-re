/* Test vDSP_DFT_zrop with N=640 (5 * 2^7) against XTC Mix=0% (h = delta[10]) and real audio! */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void cpx_mul_packed(const DSPSplitComplex *A, const DSPSplitComplex *B, DSPSplitComplex *C, size_t n2, int use_zvmul) {
    if (use_zvmul) {
        vDSP_zvmul(A, 1, B, 1, C, 1, n2, 1);
    } else {
        for (size_t k = 1; k < n2; k++) {
            float ar = A->realp[k], ai = A->imagp[k];
            float br = B->realp[k], bi = B->imagp[k];
            C->realp[k] = ar * br - ai * bi;
            C->imagp[k] = ar * bi + ai * br;
        }
    }
    C->realp[0] = A->realp[0] * B->realp[0];
    C->imagp[0] = A->imagp[0] * B->imagp[0];
}

/* Single-block test for h = delta[10] (Mix=0%) to check exact L[0..511] bit-for-bit! */
void test_dft640_delta(float *out512, size_t imp_pos_in_512, int variant) {
    /*
     * variant bits:
     *   bit 0: 0 = vDSP_DFT_zrop (real), 1 = vDSP_DFT_zop (complex)
     *   bit 1: 0 = ring=[prev_128 | curr_512], 1 = ring=[curr_512 | prev_128] (circular)
     *   bit 2: 0 = scale output by 1/(4*N), 1 = scale H by 1/(4*N), 2(bit3) = scale H by 1/(2*N) & X by 0.5
     *   bit 4: use vDSP_zvmul vs loop
     *   bit 5: use vDSP_zvma / vDSP_zvadd
     *   bit 6: ctoz vs manual even/odd split
     */
    const size_t N = 640;
    const size_t N2 = N / 2;
    int use_zop = (variant & 1) != 0;
    int scale_mode = (variant >> 1) & 3;
    int use_zvmul = (variant & 8) != 0;

    if (!use_zop) {
        vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
        vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);

        float *hr = calloc(N2, sizeof(float)), *hi = calloc(N2, sizeof(float));
        float *Hr = calloc(N2, sizeof(float)), *Hi = calloc(N2, sizeof(float));
        float *xr = calloc(N2, sizeof(float)), *xi = calloc(N2, sizeof(float));
        float *Xr = calloc(N2, sizeof(float)), *Xi = calloc(N2, sizeof(float));
        float *Yr = calloc(N2, sizeof(float)), *Yi = calloc(N2, sizeof(float));
        float *yr = calloc(N2, sizeof(float)), *yi = calloc(N2, sizeof(float));
        float *tmp = calloc(N, sizeof(float));

        /* h = delta[10] */
        tmp[10] = 1.0f;
        DSPSplitComplex h_in = { hr, hi }, H_out = { Hr, Hi };
        vDSP_ctoz((const DSPComplex *)tmp, 2, &h_in, 1, N2);
        vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);

        /* x = delta at 128 + imp_pos_in_512 */
        memset(tmp, 0, N * sizeof(float));
        tmp[128 + imp_pos_in_512] = 1.0f;
        DSPSplitComplex x_in = { xr, xi }, X_out = { Xr, Xi }, Y_spec = { Yr, Yi }, y_out = { yr, yi };
        vDSP_ctoz((const DSPComplex *)tmp, 2, &x_in, 1, N2);
        vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

        float inv4N = 1.0f / (float)(4 * N);
        float inv2N = 1.0f / (float)(2 * N);
        float half = 0.5f;

        if (scale_mode == 1) {
            vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2);
            vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
        } else if (scale_mode == 2) {
            vDSP_vsmul(Hr, 1, &half, Hr, 1, N2);
            vDSP_vsmul(Hi, 1, &half, Hi, 1, N2);
        } else if (scale_mode == 3) {
            vDSP_vsmul(Hr, 1, &inv2N, Hr, 1, N2);
            vDSP_vsmul(Hi, 1, &inv2N, Hi, 1, N2);
            vDSP_vsmul(Xr, 1, &half, Xr, 1, N2);
            vDSP_vsmul(Xi, 1, &half, Xi, 1, N2);
        }

        cpx_mul_packed(&X_out, &H_out, &Y_spec, N2, use_zvmul);

        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
        vDSP_ztoc(&y_out, 1, (DSPComplex *)tmp, 2, N2);

        if (scale_mode == 0) {
            vDSP_vsmul(tmp + 128, 1, &inv4N, out512, 1, 512);
        } else if (scale_mode == 2) {
            vDSP_vsmul(tmp + 128, 1, &inv2N, out512, 1, 512);
        } else {
            memcpy(out512, tmp + 128, 512 * sizeof(float));
        }

        free(hr); free(hi); free(Hr); free(Hi);
        free(xr); free(xi); free(Xr); free(Xi);
        free(Yr); free(Yi); free(yr); free(yi); free(tmp);
        vDSP_DFT_DestroySetup(inv);
        vDSP_DFT_DestroySetup(fwd);
    } else {
        vDSP_DFT_Setup fwd = vDSP_DFT_zop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
        vDSP_DFT_Setup inv = vDSP_DFT_zop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);
        float *hr = calloc(N, sizeof(float)), *hi = calloc(N, sizeof(float));
        float *Hr = calloc(N, sizeof(float)), *Hi = calloc(N, sizeof(float));
        float *xr = calloc(N, sizeof(float)), *xi = calloc(N, sizeof(float));
        float *Xr = calloc(N, sizeof(float)), *Xi = calloc(N, sizeof(float));
        float *Yr = calloc(N, sizeof(float)), *Yi = calloc(N, sizeof(float));
        float *yr = calloc(N, sizeof(float)), *yi = calloc(N, sizeof(float));
        hr[10] = 1.0f;
        xr[128 + imp_pos_in_512] = 1.0f;
        vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
        vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
        float invN = 1.0f / (float)N;
        if (scale_mode == 1) {
            vDSP_vsmul(Hr, 1, &invN, Hr, 1, N);
            vDSP_vsmul(Hi, 1, &invN, Hi, 1, N);
        }
        DSPSplitComplex A = { Xr, Xi }, B = { Hr, Hi }, C = { Yr, Yi };
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, N, 1);
        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
        if (scale_mode == 0) vDSP_vsmul(yr + 128, 1, &invN, out512, 1, 512);
        else memcpy(out512, yr + 128, 512 * sizeof(float));
        free(hr); free(hi); free(Hr); free(Hi);
        free(xr); free(xi); free(Xr); free(Xi);
        free(Yr); free(Yi); free(yr); free(yi);
        vDSP_DFT_DestroySetup(inv);
        vDSP_DFT_DestroySetup(fwd);
    }
}

void run_xtc_dft640(
    const float *inL, const float *inR,
    float *outL, float *outR,
    size_t n_frames, size_t block_size,
    const float *h_same, const float *h_cross, size_t h_len,
    int mode
) {
    const size_t N = 640;
    const size_t N2 = N / 2;
    int add_in_freq = (mode & 1) != 0;
    int scale_mode = (mode >> 1) & 3;
    int use_zvmul = (mode & 8) != 0;

    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);

    float *hs_r = calloc(N2, sizeof(float)), *hs_i = calloc(N2, sizeof(float));
    float *Hs_r = calloc(N2, sizeof(float)), *Hs_i = calloc(N2, sizeof(float));
    float *hc_r = calloc(N2, sizeof(float)), *hc_i = calloc(N2, sizeof(float));
    float *Hc_r = calloc(N2, sizeof(float)), *Hc_i = calloc(N2, sizeof(float));
    float *tmp = calloc(N, sizeof(float));

    DSPSplitComplex hs_in = { hs_r, hs_i }, Hs = { Hs_r, Hs_i };
    DSPSplitComplex hc_in = { hc_r, hc_i }, Hc = { Hc_r, Hc_i };

    memcpy(tmp, h_same, h_len * sizeof(float));
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs_in, 1, N2);
    vDSP_DFT_Execute(fwd, hs_r, hs_i, Hs_r, Hs_i);

    memset(tmp, 0, N * sizeof(float));
    memcpy(tmp, h_cross, h_len * sizeof(float));
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hc_in, 1, N2);
    vDSP_DFT_Execute(fwd, hc_r, hc_i, Hc_r, Hc_i);

    float inv4N = 1.0f / (float)(4 * N);
    float inv2N = 1.0f / (float)(2 * N);
    float half = 0.5f;
    if (scale_mode == 1) {
        vDSP_vsmul(Hs_r, 1, &inv4N, Hs_r, 1, N2);
        vDSP_vsmul(Hs_i, 1, &inv4N, Hs_i, 1, N2);
        vDSP_vsmul(Hc_r, 1, &inv4N, Hc_r, 1, N2);
        vDSP_vsmul(Hc_i, 1, &inv4N, Hc_i, 1, N2);
    } else if (scale_mode == 2) {
        vDSP_vsmul(Hs_r, 1, &half, Hs_r, 1, N2);
        vDSP_vsmul(Hs_i, 1, &half, Hs_i, 1, N2);
        vDSP_vsmul(Hc_r, 1, &half, Hc_r, 1, N2);
        vDSP_vsmul(Hc_i, 1, &half, Hc_i, 1, N2);
    }

    float *ringL = calloc(N, sizeof(float));
    float *ringR = calloc(N, sizeof(float));
    float *xr = calloc(N2, sizeof(float)), *xi = calloc(N2, sizeof(float));
    float *XLr = calloc(N2, sizeof(float)), *XLi = calloc(N2, sizeof(float));
    float *XRr = calloc(N2, sizeof(float)), *XRi = calloc(N2, sizeof(float));
    float *T1r = calloc(N2, sizeof(float)), *T1i = calloc(N2, sizeof(float));
    float *T2r = calloc(N2, sizeof(float)), *T2i = calloc(N2, sizeof(float));
    float *Yr = calloc(N2, sizeof(float)), *Yi = calloc(N2, sizeof(float));
    float *yr = calloc(N2, sizeof(float)), *yi = calloc(N2, sizeof(float));
    float *out1 = calloc(N, sizeof(float)), *out2 = calloc(N, sizeof(float));

    DSPSplitComplex x_in = { xr, xi }, XL = { XLr, XLi }, XR = { XRr, XRi };
    DSPSplitComplex T1 = { T1r, T1i }, T2 = { T2r, T2i }, Y = { Yr, Yi }, y_out = { yr, yi };

    size_t pos = 0;
    while (pos < n_frames) {
        size_t n_req = (n_frames - pos) < block_size ? (n_frames - pos) : block_size;
        size_t off = 0;
        while (off < n_req) {
            size_t n = (n_req - off) > 512 ? 512 : (n_req - off);
            memmove(ringL, ringL + n, (N - n) * sizeof(float));
            memmove(ringR, ringR + n, (N - n) * sizeof(float));
            memcpy(ringL + (N - n), inL + pos + off, n * sizeof(float));
            memcpy(ringR + (N - n), inR + pos + off, n * sizeof(float));

            vDSP_ctoz((const DSPComplex *)ringL, 2, &x_in, 1, N2);
            vDSP_DFT_Execute(fwd, xr, xi, XLr, XLi);
            vDSP_ctoz((const DSPComplex *)ringR, 2, &x_in, 1, N2);
            vDSP_DFT_Execute(fwd, xr, xi, XRr, XRi);

            size_t roff = N - n;
            float sc = (scale_mode == 0) ? inv4N : ((scale_mode == 2) ? inv2N : 1.0f);

            if (add_in_freq) {
                cpx_mul_packed(&XL, &Hs, &T1, N2, use_zvmul);
                cpx_mul_packed(&XR, &Hc, &T2, N2, use_zvmul);
                vDSP_zvadd(&T1, 1, &T2, 1, &Y, 1, N2);
                vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
                vDSP_ztoc(&y_out, 1, (DSPComplex *)out1, 2, N2);
                if (sc != 1.0f) vDSP_vsmul(out1 + roff, 1, &sc, outL + pos + off, 1, n);
                else memcpy(outL + pos + off, out1 + roff, n * sizeof(float));

                cpx_mul_packed(&XR, &Hs, &T1, N2, use_zvmul);
                cpx_mul_packed(&XL, &Hc, &T2, N2, use_zvmul);
                vDSP_zvadd(&T1, 1, &T2, 1, &Y, 1, N2);
                vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
                vDSP_ztoc(&y_out, 1, (DSPComplex *)out2, 2, N2);
                if (sc != 1.0f) vDSP_vsmul(out2 + roff, 1, &sc, outR + pos + off, 1, n);
                else memcpy(outR + pos + off, out2 + roff, n * sizeof(float));
            } else {
                cpx_mul_packed(&XL, &Hs, &T1, N2, use_zvmul);
                vDSP_DFT_Execute(inv, T1r, T1i, yr, yi);
                vDSP_ztoc(&y_out, 1, (DSPComplex *)out1, 2, N2);
                cpx_mul_packed(&XR, &Hc, &T2, N2, use_zvmul);
                vDSP_DFT_Execute(inv, T2r, T2i, yr, yi);
                vDSP_ztoc(&y_out, 1, (DSPComplex *)out2, 2, N2);
                if (sc != 1.0f) {
                    vDSP_vsmul(out1 + roff, 1, &sc, out1 + roff, 1, n);
                    vDSP_vsmul(out2 + roff, 1, &sc, out2 + roff, 1, n);
                }
                vDSP_vadd(out1 + roff, 1, out2 + roff, 1, outL + pos + off, 1, n);

                cpx_mul_packed(&XR, &Hs, &T1, N2, use_zvmul);
                vDSP_DFT_Execute(inv, T1r, T1i, yr, yi);
                vDSP_ztoc(&y_out, 1, (DSPComplex *)out1, 2, N2);
                cpx_mul_packed(&XL, &Hc, &T2, N2, use_zvmul);
                vDSP_DFT_Execute(inv, T2r, T2i, yr, yi);
                vDSP_ztoc(&y_out, 1, (DSPComplex *)out2, 2, N2);
                if (sc != 1.0f) {
                    vDSP_vsmul(out1 + roff, 1, &sc, out1 + roff, 1, n);
                    vDSP_vsmul(out2 + roff, 1, &sc, out2 + roff, 1, n);
                }
                vDSP_vadd(out1 + roff, 1, out2 + roff, 1, outR + pos + off, 1, n);
            }
            off += n;
        }
        pos += n_req;
    }

    free(hs_r); free(hs_i); free(Hs_r); free(Hs_i);
    free(hc_r); free(hc_i); free(Hc_r); free(Hc_i); free(tmp);
    free(ringL); free(ringR); free(xr); free(xi);
    free(XLr); free(XLi); free(XRr); free(XRi);
    free(T1r); free(T1i); free(T2r); free(T2i);
    free(Yr); free(Yi); free(yr); free(yi);
    free(out1); free(out2);
    vDSP_DFT_DestroySetup(inv);
    vDSP_DFT_DestroySetup(fwd);
}
