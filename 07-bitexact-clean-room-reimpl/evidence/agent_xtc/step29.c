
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

void test_with_h(const float *h95, const float *ref512, int sh) {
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

    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);

    double ss=0, sp=0, dot=0, sd=0; int eq=0; float mx=0;
    for (int i=0;i<512;i++){
        uint32_t ua,ub; memcpy(&ua,&ref512[i],4); memcpy(&ub,&out[i],4); if(ua==ub) eq++;
        float d = fabsf(ref512[i]-out[i]); if(d>mx) mx=d;
        if(i!=target){ ss+=ref512[i]*ref512[i]; sp+=out[i]*out[i]; dot+=ref512[i]*out[i]; sd+=d*d; }
    }
    printf("  h_avg sh=%3d: eq=%3d/512 mx=%.3e rms_d=%.3e corr=%+.6f\n", sh, eq, mx, sqrt(sd/511), dot/sqrt(ss*sp));
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
    free(tmp); free(out); free(xr); free(xi); free(Xr); free(Xi);
    free(hr); free(hi); free(Hr); free(Hi); free(Yr); free(Yi); free(yr); free(yi);
}

void test_cf_ramps(const float *ycf, const float *yold, const float *ynew) {
    /* Test exact ramp formulas for t=0..4800 */
    float ru[4801], pred[4801];
    float step = 1.0f / 4800.0f;

    /* A: 4-wide SIMD accumulator: g[0..3] = {0, step, 2*step, 3*step}, add 4*step */
    float s4 = 4.0f * step;
    float v[4] = {0.0f, step, 2.0f*step, 3.0f*step};
    for (int i = 0; i < 4800; i += 4) {
        for (int j = 0; j < 4; j++) { ru[i+j] = v[j]; v[j] += s4; }
    }
    ru[4800] = v[0];
    printf("  NEON4: ru[4608]=%.9f (err=%+.3e) ru[4800]=%.9f (err=%+.3e)\n",
           ru[4608], (double)ru[4608]-4608.0/4800.0, ru[4800], (double)ru[4800]-1.0);
    int diffs=0;
    for (int i=0; i<4800; i++) {
        pred[i] = (1.0f - ru[i]) * yold[i] + ru[i] * ynew[i];
        uint32_t ua,ub; memcpy(&ua,&ycf[i],4); memcpy(&ub,&pred[i],4); if(ua!=ub) diffs++;
    }
    printf("    NEON4 diffs=%d/4800\n", diffs);

    /* B: 8-wide SIMD accumulator */
    float s8 = 8.0f * step;
    float v8[8]; for (int j=0;j<8;j++) v8[j] = j * step;
    for (int i = 0; i < 4800; i += 8) {
        for (int j = 0; j < 8; j++) { ru[i+j] = v8[j]; v8[j] += s8; }
    }
    ru[4800] = v8[0];
    printf("  NEON8: ru[4608]=%.9f (err=%+.3e) ru[4800]=%.9f (err=%+.3e)\n",
           ru[4608], (double)ru[4608]-4608.0/4800.0, ru[4800], (double)ru[4800]-1.0);
    diffs=0;
    for (int i=0; i<4800; i++) {
        pred[i] = (1.0f - ru[i]) * yold[i] + ru[i] * ynew[i];
        uint32_t ua,ub; memcpy(&ua,&ycf[i],4); memcpy(&ub,&pred[i],4); if(ua!=ub) diffs++;
    }
    printf("    NEON8 diffs=%d/4800\n", diffs);

    /* C: scalar f32 step = 1.0f / 4800.0f, but check vDSP_vramp(0, step, 4801) with exact scalar non-FMA vs FMA! */
    float z = 0.0f;
    vDSP_vramp(&z, &step, ru, 1, 4801);
    int d_fma=0, d_nofma=0, d_rev=0;
    for (int i=0; i<4800; i++) {
        float g = ru[i], om = 1.0f - g;
        float p1 = fmaf(g, ynew[i], om * yold[i]);
        float p2 = fmaf(om, yold[i], g * ynew[i]);
        volatile float t1 = om * yold[i];
        volatile float t2 = g * ynew[i];
        float p3 = t1 + t2;
        uint32_t u, u1, u2, u3;
        memcpy(&u,&ycf[i],4); memcpy(&u1,&p1,4); memcpy(&u2,&p2,4); memcpy(&u3,&p3,4);
        if(u!=u1) d_fma++;
        if(u!=u2) d_rev++;
        if(u!=u3) d_nofma++;
    }
    printf("  vramp(4801): fma(g,new,om*old)=%d, fma(om,old,g*new)=%d, nofma=%d\n", d_fma, d_rev, d_nofma);
    fflush(stdout);
}
