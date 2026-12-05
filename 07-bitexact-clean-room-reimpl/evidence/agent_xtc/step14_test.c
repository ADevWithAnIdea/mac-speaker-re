/* Step 14: Compare diff0 vs diff256 (to see if h has residual!), AND test 64-byte aligned hoff=512 roff=0 on system_sounds! */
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

void get_var1(float *out512, int sh, int delay) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);
    float *tmp = a64(N), *out = a64(N);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / (float)(4 * N);

    tmp[128 + sh] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

    memset(tmp, 0, N*sizeof(float)); tmp[512 + delay] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);

    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    memcpy(out512, out, 512 * sizeof(float));

    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
    free(tmp); free(out); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi);
}

void run_xtc_hoff512(
    const float *inL, const float *inR,
    float *outL, float *outR,
    size_t n_frames, size_t block_size,
    const float *h_same, const float *h_cross, size_t h_len,
    int mode /* bit0: add_in_freq, bit1: sc_out_instead_of_H, bit2: scY_before_inv */
) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);

    float *tmp = a64(N), *out1 = a64(N), *out2 = a64(N);
    float *hs_r = a64(N2), *hs_i = a64(N2), *Hs_r = a64(N2), *Hs_i = a64(N2);
    float *hc_r = a64(N2), *hc_i = a64(N2), *Hc_r = a64(N2), *Hc_i = a64(N2);
    DSPSplitComplex hs={hs_r,hs_i}, Hs={Hs_r,Hs_i}, hc={hc_r,hc_i}, Hc={Hc_r,Hc_i};

    memcpy(tmp + 512, h_same, h_len * sizeof(float));
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hs_r, hs_i, Hs_r, Hs_i);

    memset(tmp, 0, N * sizeof(float));
    memcpy(tmp + 512, h_cross, h_len * sizeof(float));
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hc, 1, N2);
    vDSP_DFT_Execute(fwd, hc_r, hc_i, Hc_r, Hc_i);

    float inv4N = 1.0f / (float)(4 * N);
    int add_f = (mode & 1) != 0;
    int sc_out = (mode & 2) != 0;
    int sc_y = (mode & 4) != 0;
    if (!sc_out && !sc_y) {
        vDSP_vsmul(Hs_r, 1, &inv4N, Hs_r, 1, N2); vDSP_vsmul(Hs_i, 1, &inv4N, Hs_i, 1, N2);
        vDSP_vsmul(Hc_r, 1, &inv4N, Hc_r, 1, N2); vDSP_vsmul(Hc_i, 1, &inv4N, Hc_i, 1, N2);
    }

    float *ringL = a64(N), *ringR = a64(N);
    float *xr = a64(N2), *xi = a64(N2);
    float *XLr = a64(N2), *XLi = a64(N2), *XRr = a64(N2), *XRi = a64(N2);
    float *T1r = a64(N2), *T1i = a64(N2), *T2r = a64(N2), *T2i = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex xs={xr,xi}, XL={XLr,XLi}, XR={XRr,XRi}, T1={T1r,T1i}, T2={T2r,T2i}, Y={Yr,Yi}, ys={yr,yi};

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

            vDSP_ctoz((const DSPComplex *)ringL, 2, &xs, 1, N2);
            vDSP_DFT_Execute(fwd, xr, xi, XLr, XLi);
            vDSP_ctoz((const DSPComplex *)ringR, 2, &xs, 1, N2);
            vDSP_DFT_Execute(fwd, xr, xi, XRr, XRi);

            size_t roff = 512 - n; /* Wait: when n=512, roff=0; when n=256, ring has new at 384..639, +512 mod 640 = 256..511! */
            if (add_f) {
                vDSP_zvmul(&XL, 1, &Hs, 1, &T1, 1, N2, 1); T1r[0]=XLr[0]*Hs_r[0]; T1i[0]=XLi[0]*Hs_i[0];
                vDSP_zvmul(&XR, 1, &Hc, 1, &T2, 1, N2, 1); T2r[0]=XRr[0]*Hc_r[0]; T2i[0]=XRi[0]*Hc_i[0];
                vDSP_zvadd(&T1, 1, &T2, 1, &Y, 1, N2);
                if (sc_y) { vDSP_vsmul(Yr, 1, &inv4N, Yr, 1, N2); vDSP_vsmul(Yi, 1, &inv4N, Yi, 1, N2); }
                vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
                vDSP_ztoc(&ys, 1, (DSPComplex *)out1, 2, N2);
                if (sc_out) vDSP_vsmul(out1 + roff, 1, &inv4N, outL + pos + off, 1, n);
                else memcpy(outL + pos + off, out1 + roff, n * sizeof(float));

                vDSP_zvmul(&XR, 1, &Hs, 1, &T1, 1, N2, 1); T1r[0]=XRr[0]*Hs_r[0]; T1i[0]=XRi[0]*Hs_i[0];
                vDSP_zvmul(&XL, 1, &Hc, 1, &T2, 1, N2, 1); T2r[0]=XLr[0]*Hc_r[0]; T2i[0]=XLi[0]*Hc_i[0];
                vDSP_zvadd(&T1, 1, &T2, 1, &Y, 1, N2);
                if (sc_y) { vDSP_vsmul(Yr, 1, &inv4N, Yr, 1, N2); vDSP_vsmul(Yi, 1, &inv4N, Yi, 1, N2); }
                vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
                vDSP_ztoc(&ys, 1, (DSPComplex *)out2, 2, N2);
                if (sc_out) vDSP_vsmul(out2 + roff, 1, &inv4N, outR + pos + off, 1, n);
                else memcpy(outR + pos + off, out2 + roff, n * sizeof(float));
            } else {
                vDSP_zvmul(&XL, 1, &Hs, 1, &T1, 1, N2, 1); T1r[0]=XLr[0]*Hs_r[0]; T1i[0]=XLi[0]*Hs_i[0];
                if (sc_y) { vDSP_vsmul(T1r, 1, &inv4N, T1r, 1, N2); vDSP_vsmul(T1i, 1, &inv4N, T1i, 1, N2); }
                vDSP_DFT_Execute(inv, T1r, T1i, yr, yi);
                vDSP_ztoc(&ys, 1, (DSPComplex *)out1, 2, N2);
                vDSP_zvmul(&XR, 1, &Hc, 1, &T2, 1, N2, 1); T2r[0]=XRr[0]*Hc_r[0]; T2i[0]=XRi[0]*Hc_i[0];
                if (sc_y) { vDSP_vsmul(T2r, 1, &inv4N, T2r, 1, N2); vDSP_vsmul(T2i, 1, &inv4N, T2i, 1, N2); }
                vDSP_DFT_Execute(inv, T2r, T2i, yr, yi);
                vDSP_ztoc(&ys, 1, (DSPComplex *)out2, 2, N2);
                if (sc_out) {
                    vDSP_vsmul(out1 + roff, 1, &inv4N, out1 + roff, 1, n);
                    vDSP_vsmul(out2 + roff, 1, &inv4N, out2 + roff, 1, n);
                }
                vDSP_vadd(out1 + roff, 1, out2 + roff, 1, outL + pos + off, 1, n);

                vDSP_zvmul(&XR, 1, &Hs, 1, &T1, 1, N2, 1); T1r[0]=XRr[0]*Hs_r[0]; T1i[0]=XRi[0]*Hs_i[0];
                if (sc_y) { vDSP_vsmul(T1r, 1, &inv4N, T1r, 1, N2); vDSP_vsmul(T1i, 1, &inv4N, T1i, 1, N2); }
                vDSP_DFT_Execute(inv, T1r, T1i, yr, yi);
                vDSP_ztoc(&ys, 1, (DSPComplex *)out1, 2, N2);
                vDSP_zvmul(&XL, 1, &Hc, 1, &T2, 1, N2, 1); T2r[0]=XLr[0]*Hc_r[0]; T2i[0]=XLi[0]*Hc_i[0];
                if (sc_y) { vDSP_vsmul(T2r, 1, &inv4N, T2r, 1, N2); vDSP_vsmul(T2i, 1, &inv4N, T2i, 1, N2); }
                vDSP_DFT_Execute(inv, T2r, T2i, yr, yi);
                vDSP_ztoc(&ys, 1, (DSPComplex *)out2, 2, N2);
                if (sc_out) {
                    vDSP_vsmul(out1 + roff, 1, &inv4N, out1 + roff, 1, n);
                    vDSP_vsmul(out2 + roff, 1, &inv4N, out2 + roff, 1, n);
                }
                vDSP_vadd(out1 + roff, 1, out2 + roff, 1, outR + pos + off, 1, n);
            }
            off += n;
        }
        pos += n_req;
    }

    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
    free(tmp); free(out1); free(out2); free(hs_r); free(hs_i); free(Hs_r); free(Hs_i);
    free(hc_r); free(hc_i); free(Hc_r); free(Hc_i); free(ringL); free(ringR);
    free(xr); free(xi); free(XLr); free(XLi); free(XRr); free(XRi);
    free(T1r); free(T1i); free(T2r); free(T2i); free(Yr); free(Yi); free(yr); free(yi);
}
