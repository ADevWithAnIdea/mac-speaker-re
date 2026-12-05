
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64_off(size_t n, int off) {
    void *p = NULL; posix_memalign(&p, 4096, (n + 64)*4); memset(p, 0, (n + 64)*4);
    return ((float *)p) + off;
}

static void sc(const char *tag, const float *ref, const float *pred) {
    int eq=0; double ss=0, sp=0, dot=0, sd=0;
    for (int i=0;i<512;i++){
        uint32_t ua,ub; memcpy(&ua,&ref[i],4); memcpy(&ub,&pred[i],4); if(ua==ub) eq++;
        ss+=ref[i]*ref[i]; sp+=pred[i]*pred[i]; dot+=ref[i]*pred[i]; sd+=(ref[i]-pred[i])*(ref[i]-pred[i]);
    }
    printf("  %-52s eq=%3d/512 corr=%+.6f rms_p=%.2e rms_d=%.2e\n", tag, eq, dot/sqrt(ss*sp), sqrt(sp/512), sqrt(sd/512));
}

void decomp_blk1(const float *blk1) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);
    float inv4N = 1.0f / (float)(4*N);

    float *tmp = a64_off(N, 0), *out = a64_off(N, 0);
    float *hr = a64_off(N2, 0), *hi = a64_off(N2, 0), *Hr = a64_off(N2, 0), *Hi = a64_off(N2, 0);
    float *Yr = a64_off(N2, 0), *Yi = a64_off(N2, 0), *yr = a64_off(N2, 0), *yi = a64_off(N2, 0);
    DSPSplitComplex hs={hr,hi}, ys={yr,yi};

    /* 1. PURE INV_640 of ideal f64 Y = 2 * e^{-j 2pi k * 522 / 640} / (4*640) = e^{-j 2pi k * 522 / 640} / (2*640)
     * Wait: INV_640(2 * e^{-j2pik*522/640} / (2*N)) = delta[522] -> so Y = (1/N) * e^{-j2pik*522/N}! */
    for (int al_y = 0; al_y < 2; al_y++) {
        for (int al_o = 0; al_o < 2; al_o++) {
            float *AYr = a64_off(N2, al_y ? 4 : 0), *AYi = a64_off(N2, al_y ? 4 : 0);
            float *Ayr = a64_off(N2, al_o ? 4 : 0), *Ayi = a64_off(N2, al_o ? 4 : 0);
            DSPSplitComplex Ays = {Ayr, Ayi};
            AYr[0] = 1.0f / (float)N; AYi[0] = 1.0f / (float)N;
            for (size_t k = 1; k < N2; k++) {
                double ang = -2.0 * M_PI * (double)k * 522.0 / (double)N;
                AYr[k] = (float)(cos(ang) / (double)N);
                AYi[k] = (float)(sin(ang) / (double)N);
            }
            vDSP_DFT_Execute(inv, AYr, AYi, Ayr, Ayi);
            vDSP_ztoc(&Ays, 1, (DSPComplex *)out, 2, N2);
            char tag[64]; snprintf(tag, sizeof(tag), "PURE INV_640(ideal delta[522]) al_y=%d al_o=%d", al_y, al_o);
            sc(tag, blk1, out);
        }
    }

    /* 2. PURE FWD_640(delta[522]) -> exact f64 IDFT! */
    for (int al_i = 0; al_i < 2; al_i++) {
        for (int al_o = 0; al_o < 2; al_o++) {
            float *Ahr = a64_off(N2, al_i ? 4 : 0), *Ahi = a64_off(N2, al_i ? 4 : 0);
            float *AHr = a64_off(N2, al_o ? 4 : 0), *AHi = a64_off(N2, al_o ? 4 : 0);
            DSPSplitComplex Ahs = {Ahr, Ahi};
            memset(tmp, 0, N*4); tmp[522] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &Ahs, 1, N2);
            vDSP_DFT_Execute(fwd, Ahr, Ahi, AHr, AHi);
            vDSP_vsmul(AHr, 1, &inv4N, AHr, 1, N2); vDSP_vsmul(AHi, 1, &inv4N, AHi, 1, N2);
            for (int n = 0; n < 512; n++) {
                /* INV_640(2 * H) = 2 * [H[0] + H_nyq*(-1)^n + 2*sum_{k=1}^{319} Re(H[k] e^{j2pikn/N})] */
                double acc = (double)AHr[0] + (double)AHi[0] * ((n & 1) ? -1.0 : 1.0);
                for (size_t k = 1; k < N2; k++) {
                    double ang = 2.0 * M_PI * (double)k * (double)n / (double)N;
                    acc += 2.0 * ((double)AHr[k] * cos(ang) - (double)AHi[k] * sin(ang));
                }
                out[n] = (float)(2.0 * acc);
            }
            char tag[64]; snprintf(tag, sizeof(tag), "PURE FWD_640(delta[522]) + ideal INV al=%d,%d", al_i, al_o);
            sc(tag, blk1, out);
        }
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
