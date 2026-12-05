
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL; posix_memalign(&p, 4096, (n + 64)*4); memset(p, 0, (n + 64)*4);
    return (float *)p;
}

static void run_blk1(vDSP_DFT_Setup fwd, vDSP_DFT_Setup inv, const float *h95, float *out512) {
    const size_t N = 640, N2 = 320;
    float inv4N = 1.0f / (float)(4*N);
    float *tmp = a64(N), *out = a64(N);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    memcpy(tmp + 512, h95, 95 * 4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    memset(tmp, 0, N*4); tmp[0] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    memcpy(out512, out, 512 * 4);
    free(tmp); free(out); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi);
}

void test_perturb(const float *ref_t0, const float *ref_tk) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, 640, vDSP_DFT_INVERSE);
    float h0[95] = {0}, hp[95] = {0};
    h0[10] = 1.0f; hp[10] = 1.0f;
    float o0[512], op[512];
    run_blk1(fwd, inv, h0, o0);

    /* Perturb hp[0..94] by 4e-9 pseudo-random noise (simulating 1024-pt IFFT noise) */
    uint32_t st = 12345;
    for (int i = 0; i < 95; i++) {
        if (i == 10) continue;
        st = st * 1664525u + 1013904223u;
        float u = ((float)(st >> 8) / (float)(1 << 24)) * 2.0f - 1.0f;
        hp[i] = u * 7e-9f; /* rms ~ 4e-9 */
    }
    run_blk1(fwd, inv, hp, op);

    double s0=0, sp=0, dot=0, sd=0; int eq=0;
    for (int i=0;i<512;i++){
        uint32_t ua,ub; memcpy(&ua,&o0[i],4); memcpy(&ub,&op[i],4); if(ua==ub) eq++;
        s0+=o0[i]*o0[i]; sp+=op[i]*op[i]; dot+=o0[i]*op[i]; sd+=(o0[i]-op[i])*(o0[i]-op[i]);
    }
    printf("Self-perturbation (exact delta vs delta + 4e-9 noise on 0..94):\n");
    printf("  eq=%d/512, corr=%+.5f, rms0=%.2e, rmsp=%.2e, rms_d=%.2e\n",
           eq, dot/sqrt(s0*sp), sqrt(s0/512), sqrt(sp/512), sqrt(sd/512));

    /* Compare Oracle blk1_sh384(Tukey=0) vs Oracle blk1_sh384(Tukey=0.1988)! */
    s0=0; sp=0; dot=0; sd=0; eq=0;
    for (int i=0;i<512;i++){
        uint32_t ua,ub; memcpy(&ua,&ref_t0[i],4); memcpy(&ub,&ref_tk[i],4); if(ua==ub) eq++;
        s0+=ref_t0[i]*ref_t0[i]; sp+=ref_tk[i]*ref_tk[i]; dot+=ref_t0[i]*ref_tk[i]; sd+=(ref_t0[i]-ref_tk[i])*(ref_t0[i]-ref_tk[i]);
    }
    printf("Oracle self-comparison blk1_sh384 (Tukey=0.0 vs Tukey=0.1988):\n");
    printf("  eq=%d/512, corr=%+.5f, rms_t0=%.2e, rms_tk=%.2e, rms_d=%.2e\n",
           eq, dot/sqrt(s0*sp), sqrt(s0/512), sqrt(sp/512), sqrt(sd/512));

    /* Also compare o0 (our delta[522]) against ref_t0 and ref_tk! */
    for (int which = 0; which < 2; which++) {
        const float *r = which ? ref_tk : ref_t0;
        s0=0; sp=0; dot=0; sd=0; eq=0;
        for (int i=0;i<512;i++){
            uint32_t ua,ub; memcpy(&ua,&o0[i],4); memcpy(&ub,&r[i],4); if(ua==ub) eq++;
            s0+=o0[i]*o0[i]; sp+=r[i]*r[i]; dot+=o0[i]*r[i]; sd+=(o0[i]-r[i])*(o0[i]-r[i]);
        }
        printf("Our delta[522] vs Oracle blk1_sh384 (%s): eq=%d/512, corr=%+.5f, rms_d=%.2e\n",
               which ? "Tuk=0.1988" : "Tuk=0.0", eq, dot/sqrt(s0*sp), sqrt(sd/512));
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
