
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

void test_mul_variants(const float *h95, const float *ref512, int sh) {
    const size_t N = 640, N2 = 320;
    int target = sh + 10;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);
    float *tmp = a64(N), *out = a64(N);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex xs={xr,xi}, Xs={Xr,Xi}, hs={hr,hi}, Hs={Hr,Hi}, Ys={Yr,Yi}, ys={yr,yi};

    tmp[128 + sh] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

    memset(tmp, 0, N*4); memcpy(tmp + 512, h95, 95 * 4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    float inv4N = 1.0f / (float)(4*N);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);

    double ss=0;
    for (int i=0;i<512;i++) if(i!=target) ss += (double)ref512[i]*ref512[i];

    for (int m = 0; m < 6; m++) {
        if (m == 0) {
            vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
        } else if (m == 1) {
            /* Start zvmul at k=1 (unaligned!) */
            DSPSplitComplex X1={Xr+1, Xi+1}, H1={Hr+1, Hi+1}, Y1={Yr+1, Yi+1};
            vDSP_zvmul(&X1, 1, &H1, 1, &Y1, 1, N2 - 1, 1);
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
        } else if (m == 2) {
            /* Pure non-FMA scalar */
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
            for (size_t k = 1; k < N2; k++) {
                volatile float a = Xr[k]*Hr[k], b = Xi[k]*Hi[k];
                volatile float c = Xr[k]*Hi[k], d = Xi[k]*Hr[k];
                Yr[k] = a - b; Yi[k] = c + d;
            }
        } else if (m == 3) {
            /* FMA: fma(Xr, Hr, -Xi*Hi) */
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
            for (size_t k = 1; k < N2; k++) {
                Yr[k] = fmaf(Xr[k], Hr[k], -(Xi[k]*Hi[k]));
                Yi[k] = fmaf(Xr[k], Hi[k],  (Xi[k]*Hr[k]));
            }
        } else if (m == 4) {
            /* FMA reversed: fma(-Xi, Hi, Xr*Hr) */
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
            for (size_t k = 1; k < N2; k++) {
                Yr[k] = fmaf(-Xi[k], Hi[k], Xr[k]*Hr[k]);
                Yi[k] = fmaf( Xi[k], Hr[k], Xr[k]*Hi[k]);
            }
        } else if (m == 5) {
            /* Exact f64 complex mul cast to f32 */
            Yr[0] = (float)((double)Xr[0]*(double)Hr[0]);
            Yi[0] = (float)((double)Xi[0]*(double)Hi[0]);
            for (size_t k = 1; k < N2; k++) {
                Yr[k] = (float)((double)Xr[k]*Hr[k] - (double)Xi[k]*Hi[k]);
                Yi[k] = (float)((double)Xr[k]*Hi[k] + (double)Xi[k]*Hr[k]);
            }
        }
        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
        double sp=0, dot=0, sd=0; int eq=0;
        for (int i=0;i<512;i++){
            uint32_t ua,ub; memcpy(&ua,&ref512[i],4); memcpy(&ub,&out[i],4); if(ua==ub) eq++;
            if(i!=target){ float d=ref512[i]-out[i]; sp+=out[i]*out[i]; dot+=ref512[i]*out[i]; sd+=d*d; }
        }
        const char *names[] = {"zvmul(0..319)", "zvmul(1..319)", "scalar_nofma", "fma_1", "fma_2", "f64_mul"};
        printf("  sh=%3d %-15s: eq=%3d/512 rms_d=%.3e corr=%+.6f\n", sh, names[m], eq, sqrt(sd/511), dot/sqrt(ss*sp));
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
    free(tmp); free(out); free(xr); free(xi); free(Xr); free(Xi);
    free(hr); free(hi); free(Hr); free(Hi); free(Yr); free(Yi); free(yr); free(yi);
}
