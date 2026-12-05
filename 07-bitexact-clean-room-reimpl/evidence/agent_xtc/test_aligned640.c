/* Test 64-byte vs 16-byte aligned vDSP_DFT_zrop(N=640) at xoff=128, hoff=512, roff=0 against Oracle Mix=0%! */
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *alloc_aligned(size_t n_floats, int align_mode) {
    /* align_mode: 0 -> %64==0, 1 -> %64==16, 2 -> %64==4 (unaligned) */
    void *p = NULL;
    posix_memalign(&p, 4096, (n_floats + 32) * sizeof(float));
    memset(p, 0, (n_floats + 32) * sizeof(float));
    float *fp = (float *)p;
    if (align_mode == 1) return fp + 4;
    if (align_mode == 2) return fp + 1;
    return fp;
}

void test_aligned_640(const float *ref512) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);

    for (int al_in = 0; al_in < 2; al_in++) {
        for (int al_out = 0; al_out < 2; al_out++) {
            float *tmp = alloc_aligned(N, 0);
            float *out = alloc_aligned(N, 0);
            float *hr = alloc_aligned(N2, al_in), *hi = alloc_aligned(N2, al_in);
            float *Hr = alloc_aligned(N2, al_out), *Hi = alloc_aligned(N2, al_out);
            float *xr = alloc_aligned(N2, al_in), *xi = alloc_aligned(N2, al_in);
            float *Xr = alloc_aligned(N2, al_out), *Xi = alloc_aligned(N2, al_out);
            float *Yr = alloc_aligned(N2, al_out), *Yi = alloc_aligned(N2, al_out);
            float *yr = alloc_aligned(N2, al_in), *yi = alloc_aligned(N2, al_in);
            DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};

            memset(tmp, 0, N*sizeof(float)); tmp[128] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
            vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

            for (int hmode = 0; hmode < 3; hmode++) {
                /* 0: tmp[522]=1 (+1 mul), 1: tmp[118]=1 (-1 mul), 2: tmp[10]=1 (roff=128) */
                memset(tmp, 0, N*sizeof(float));
                if (hmode == 0) tmp[522] = 1.0f;
                else if (hmode == 1) tmp[118] = 1.0f;
                else tmp[10] = 1.0f;
                vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
                vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);

                for (int sc = 0; sc < 4; sc++) {
                    /* copy H */
                    float *Hrc = alloc_aligned(N2, al_out), *Hic = alloc_aligned(N2, al_out);
                    memcpy(Hrc, Hr, N2*sizeof(float)); memcpy(Hic, Hi, N2*sizeof(float));
                    DSPSplitComplex Hsc = {Hrc, Hic};
                    float inv4N = 1.0f / (float)(4*N), inv2N = 1.0f / (float)(2*N), half = 0.5f;
                    if (sc == 0) { vDSP_vsmul(Hrc,1,&inv4N,Hrc,1,N2); vDSP_vsmul(Hic,1,&inv4N,Hic,1,N2); }
                    else if (sc == 2) { vDSP_vsmul(Hrc,1,&inv2N,Hrc,1,N2); vDSP_vsmul(Hic,1,&inv2N,Hic,1,N2); }
                    else if (sc == 3) { vDSP_vsmul(Hrc,1,&half,Hrc,1,N2); vDSP_vsmul(Hic,1,&half,Hic,1,N2); }

                    for (int zm = 0; zm < 2; zm++) {
                        if (hmode == 1) {
                            if (zm == 0) vDSP_zvmul(&Hsc, 1, &Xs, 1, &Ys, 1, N2, -1);
                            else {
                                for (size_t k = 1; k < N2; k++) {
                                    Yr[k] = Hrc[k]*Xr[k] + Hic[k]*Xi[k];
                                    Yi[k] = Hrc[k]*Xi[k] - Hic[k]*Xr[k];
                                }
                            }
                        } else {
                            if (zm == 0) vDSP_zvmul(&Xs, 1, &Hsc, 1, &Ys, 1, N2, 1);
                            else {
                                for (size_t k = 1; k < N2; k++) {
                                    Yr[k] = Xr[k]*Hrc[k] - Xi[k]*Hic[k];
                                    Yi[k] = Xr[k]*Hic[k] + Xi[k]*Hrc[k];
                                }
                            }
                        }
                        Yr[0] = Xr[0]*Hrc[0];
                        Yi[0] = Xi[0]*Hic[0];

                        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
                        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
                        float *res = (hmode == 2) ? (out + 128) : out;
                        if (sc == 1) vDSP_vsmul(res, 1, &inv4N, res, 1, 512);
                        else if (sc == 2) vDSP_vsmul(res, 1, &half, res, 1, 512);
                        else if (sc == 3) vDSP_vsmul(res, 1, &inv2N, res, 1, 512);

                        int eq = 0; double ss=0, sp=0, dot=0; float mx=0;
                        for (int i = 0; i < 512; i++) {
                            uint32_t ua, ub; memcpy(&ua, &ref512[i], 4); memcpy(&ub, &res[i], 4);
                            if (ua == ub) eq++;
                            float d = fabsf(ref512[i] - res[i]); if (d > mx) mx = d;
                            if (i != 10) { ss += ref512[i]*ref512[i]; sp += res[i]*res[i]; dot += ref512[i]*res[i]; }
                        }
                        double corr = dot / sqrt(ss * sp);
                        if (eq >= 5 || corr > 0.45) {
                            printf("al_in=%d al_out=%d hm=%d sc=%d zm=%d | eq=%3d/512 mx=%.3e corr=%+.6f p0=%+.9e\n",
                                   al_in, al_out, hmode, sc, zm, eq, mx, corr, res[0]);
                        }
                    }
                }
            }
        }
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv);
    vDSP_DFT_DestroySetup(fwd);
}
