
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL; posix_memalign(&p, 4096, (n + 128)*4); memset(p, 0, (n + 128)*4);
    return (float *)p;
}

static void synth_0ulp(
    const float *W11r, const float *W11i, const float *W12r, const float *W12i,
    float lp_f, float lp_o, float hp_f, float hp_o,
    float tuk_alpha, float gd_pct, float mix_pct, float sr,
    float *hS_out, float *hC_out
) {
    const int Nfft = 1024, N2 = 512, Ntaps = 95;
    int delay = (int)ceilf((float)Ntaps * gd_pct / 100.0f - 0.5f);
    float delay_f = ((float)delay / sr) * sr;
    float mix = mix_pct / 100.0f;

    float *ph_r = a64(N2), *ph_i = a64(N2);
    ph_r[0] = 1.0f; ph_i[0] = (delay & 1) ? -1.0f : 1.0f;
    for (int k = 1; k < N2; k++) {
        double ang = -2.0 * M_PI * (double)k * (double)delay_f / (double)Nfft;
        ph_r[k] = (float)cos(ang); ph_i[k] = (float)sin(ang);
    }
    float w[95]; for (int n=0; n<Ntaps; n++) w[n] = 1.0f;
    if (tuk_alpha > 0.0f) {
        float N1 = (float)(Ntaps - 1);
        float c_tuk = (float)(2.0 * M_PI / (double)tuk_alpha);
        for (int n = 0; n < Ntaps; n++) {
            float x = (float)n / N1;
            if (x < tuk_alpha * 0.5f) w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - tuk_alpha * 0.5f)));
            else if (x > 1.0f - tuk_alpha * 0.5f) w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - 1.0f + tuk_alpha * 0.5f)));
        }
    }
    float M[512] = {0};
    for (int k = 1; k < N2; k++) {
        float ff = (float)k * sr / (float)Nfft;
        float Mhp = 1.0f / (1.0f + expf(hp_o * logf(hp_f / ff)));
        float Mlp = 1.0f - 1.0f / (1.0f + expf(lp_o * logf(lp_f / ff)));
        M[k] = mix * (Mhp * Mlp);
    }
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, Nfft, vDSP_DFT_INVERSE);
    float *er = a64(N2), *ei = a64(N2), *r512 = a64(N2), *i512 = a64(N2), *o512r = a64(N2), *o512i = a64(N2);
    float h1k[1024];
    DSPSplitComplex A={er,ei}, B={ph_r,ph_i}, C={r512,i512}, O={o512r,o512i};
    float sc = 1.0f / 1024.0f;
    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        float *hout = ch ? hC_out : hS_out;
        er[0] = ch ? 0.0f : 1.0f; ei[0] = 0.0f;
        for (int k = 1; k < N2; k++) {
            if (ch == 0) { er[k] = M[k] * Wr[k] + (1.0f - M[k]); ei[k] = M[k] * Wi[k]; }
            else         { er[k] = M[k] * Wr[k];                 ei[k] = M[k] * Wi[k]; }
        }
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, N2, 1);
        r512[0] = ch ? 0.0f : 1.0f;
        i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(r512[511], i512[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, N2);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, Nfft);
        float sf = 0.0f, sk = 0.0f;
        vDSP_sve(h1k, 1, &sf, Nfft);
        vDSP_vmul(h1k, 1, w, 1, hout, 1, Ntaps);
        vDSP_sve(hout, 1, &sk, Ntaps);
        float dc = (sf - sk) / (float)Ntaps;
        vDSP_vsadd(hout, 1, &dc, hout, 1, Ntaps);
    }
    vDSP_DFT_DestroySetup(inv1k);
    free(ph_r); free(ph_i); free(er); free(ei); free(r512); free(i512); free(o512r); free(o512i);
}

static void run_conv_stream(const float *hS, const float *hC, const float *inL, const float *inR,
                            float *oL, float *oR, int n_frames, int reset_at) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, 640, vDSP_DFT_INVERSE);
    float *tmp=a64(640),*xr=a64(320),*xi=a64(320),*XLr=a64(320),*XLi=a64(320),*XRr=a64(320),*XRi=a64(320);
    float *Yr=a64(320),*Yi=a64(320),*yr=a64(320),*yi=a64(320),*o1=a64(640),*o2=a64(640);
    float *HSr=a64(320),*HSi=a64(320),*HCr=a64(320),*HCi=a64(320);
    DSPSplitComplex xs={xr,xi},XL={XLr,XLi},XR={XRr,XRi},HS={HSr,HSi},HC={HCr,HCi},Y={Yr,Yi},ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;
    memcpy(tmp+512,hS,95*4); vDSP_ctoz((const DSPComplex*)tmp,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,HSr,HSi);
    vDSP_vsmul(HSr,1,&inv4N,HSr,1,320); vDSP_vsmul(HSi,1,&inv4N,HSi,1,320);
    memset(tmp,0,640*4); memcpy(tmp+512,hC,95*4); vDSP_ctoz((const DSPComplex*)tmp,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,HCr,HCi);
    vDSP_vsmul(HCr,1,&inv4N,HCr,1,320); vDSP_vsmul(HCi,1,&inv4N,HCi,1,320);

    float *rL=a64(640),*rR=a64(640);
    for (int pos = 0; pos < n_frames; pos += 512) {
        if (pos == reset_at) { memset(rL, 0, 640*4); memset(rR, 0, 640*4); }
        memmove(rL,rL+512,128*4); memcpy(rL+128,inL+pos,512*4);
        memmove(rR,rR+512,128*4); memcpy(rR+128,inR+pos,512*4);
        vDSP_ctoz((const DSPComplex*)rL,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XLr,XLi);
        vDSP_ctoz((const DSPComplex*)rR,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XRr,XRi);
        vDSP_zvmul(&XL,1,&HS,1,&Y,1,320,1); Yr[0]=XLr[0]*HSr[0]; Yi[0]=XLi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XR,1,&HC,1,&Y,1,320,1); Yr[0]=XRr[0]*HCr[0]; Yi[0]=XRi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1,1,o2,1,oL+pos,1,512);
        vDSP_zvmul(&XR,1,&HS,1,&Y,1,320,1); Yr[0]=XRr[0]*HSr[0]; Yi[0]=XRi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XL,1,&HC,1,&Y,1,320,1); Yr[0]=XLr[0]*HCr[0]; Yi[0]=XLi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1,1,o2,1,oR+pos,1,512);
    }
    free(rL);free(rR);free(tmp);free(xr);free(xi);free(XLr);free(XLi);free(XRr);free(XRi);
    free(Yr);free(Yi);free(yr);free(yi);free(o1);free(o2);free(HSr);free(HSi);free(HCr);free(HCi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}


static void cmp_r(const char *tag, const float *rL, const float *rR, const float *oL, const float *oR, int n) {
    int eq = 0, first_i = -1; float mx = 0.0f; uint32_t mu = 0;
    for (int i = 0; i < n; i++) for (int c = 0; c < 2; c++) {
        float a = c ? rR[i] : rL[i], b = c ? oR[i] : oL[i];
        uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
        if (ua == ub) eq++;
        else {
            if (first_i < 0) first_i = i;
            uint32_t u = (ua > ub) ? (ua - ub) : (ub - ua);
            if (u > mu) mu = u;
        }
        float d = fabsf(a - b); if (d > mx) mx = d;
    }
    printf("  %-44s eq=%5d/%5d first=%4d max_ulp=%4u max_abs=%.2e\n", tag, eq, 2*n, first_i, mu, mx);
}

void inspect_cf(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                const float *inL, const float *inR, const float *refL, const float *refR) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yo1L[10240], yo1R[10240], yn1L[10240], yn1R[10240], yn2L[10240], yn2R[10240];
    run_conv_stream(hSo, hCo, inL, inR, yo1L, yo1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn1L, yn1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 5120);

    float *ru = a64(5120), *rd = a64(5120), *oL = a64(5120), *oR = a64(5120), *tL = a64(5120), *tR = a64(5120);
    float zero = 0.0f, step = 1.0f / 4800.0f;
    vDSP_vramp(&zero, &step, ru, 1, 4801);
    for (int i = 0; i < 4801; i++) rd[i] = 1.0f - ru[i];

    /* Print first 15 samples of CF1 where |yn - yo| > 0.01 and compare g_obs vs ru[i]! */
    printf("=== CF1 sample-by-sample g_obs vs ru_vramp ===\n");
    int shown = 0;
    for (int i = 0; i <= 4800; i++) {
        double diff = (double)yn1L[i] - (double)yo1L[i];
        if (fabs(diff) > 0.05 && (i < 50 || i == 255 || i == 256 || i == 511 || i == 512 || i == 1024 || i == 2400 || i == 4096 || i >= 4795)) {
            double g_obs = ((double)refL[i] - (double)yo1L[i]) / diff;
            float f_obs = (float)g_obs;
            uint32_t u_obs, u_ru; memcpy(&u_obs, &f_obs, 4); memcpy(&u_ru, &ru[i], 4);
            printf("  i=%4d | g_obs=%.9f ru_vramp=%.9f (diff=%+.3e) | i/4800=%.9f (diff=%+.3e)\n",
                   i, g_obs, ru[i], g_obs - ru[i], (double)i/4800.0, g_obs - (double)i/4800.0);
            if (++shown > 25) break;
        }
    }

    /* Test blend formulas on BOTH CF1 and CF2 using ru = vramp(0, 1/4800, 4801) AND rd = 1 - ru: */
    printf("\n=== Blend formulas with ru=vramp(0, 1/4800, 4801) ===\n");
    for (int w = 0; w < 2; w++) {
        const float *aL = w ? (yn1L+5120) : yo1L, *aR = w ? (yn1R+5120) : yo1R;
        const float *bL = w ? (yn2L+5120) : yn1L, *bR = w ? (yn2R+5120) : yn1R;
        const float *rL = w ? (refL+5120) : refL, *rR = w ? (refR+5120) : refR;
        const char *wn = w ? "CF2" : "CF1";

        /* 1. vDSP_vmma(a, rd, b, ru) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        vDSP_vmma(aL,1,rd,1, bL,1,ru,1, oL,1,4801);
        vDSP_vmma(aR,1,rd,1, bR,1,ru,1, oR,1,4801);
        cmp_r(w ? "CF2 vDSP_vmma(a,rd,b,ru)" : "CF1 vDSP_vmma(a,rd,b,ru)", rL, rR, oL, oR, 5120);

        /* 2. vDSP_vmma(b, ru, a, rd) (swapped order!) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        vDSP_vmma(bL,1,ru,1, aL,1,rd,1, oL,1,4801);
        vDSP_vmma(bR,1,ru,1, aR,1,rd,1, oR,1,4801);
        cmp_r(w ? "CF2 vDSP_vmma(b,ru,a,rd)" : "CF1 vDSP_vmma(b,ru,a,rd)", rL, rR, oL, oR, 5120);

        /* 3. vDSP_vsub(a, b) -> t = b - a; vDSP_vma(t, ru, a) -> a + ru*(b-a) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        vDSP_vsub(aL,1, bL,1, tL,1, 4801); vDSP_vma(tL,1, ru,1, aL,1, oL,1, 4801);
        vDSP_vsub(aR,1, bR,1, tR,1, 4801); vDSP_vma(tR,1, ru,1, aR,1, oR,1, 4801);
        cmp_r(w ? "CF2 vDSP_vsub+vma a+ru*(b-a)" : "CF1 vDSP_vsub+vma a+ru*(b-a)", rL, rR, oL, oR, 5120);

        /* 4. vDSP_vmul(a, rd) + vDSP_vma(b, ru, t) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        vDSP_vmul(aL,1, rd,1, tL,1, 4801); vDSP_vma(bL,1, ru,1, tL,1, oL,1, 4801);
        vDSP_vmul(aR,1, rd,1, tR,1, 4801); vDSP_vma(bR,1, ru,1, tR,1, oR,1, 4801);
        cmp_r(w ? "CF2 vmul(a,rd)+vma(b,ru)" : "CF1 vmul(a,rd)+vma(b,ru)", rL, rR, oL, oR, 5120);

        /* 5. vDSP_vmul(b, ru) + vDSP_vma(a, rd, t) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        vDSP_vmul(bL,1, ru,1, tL,1, 4801); vDSP_vma(aL,1, rd,1, tL,1, oL,1, 4801);
        vDSP_vmul(bR,1, ru,1, tR,1, 4801); vDSP_vma(aR,1, rd,1, tR,1, oR,1, 4801);
        cmp_r(w ? "CF2 vmul(b,ru)+vma(a,rd)" : "CF1 vmul(b,ru)+vma(a,rd)", rL, rR, oL, oR, 5120);

        /* 6. fmaf(a, rd, b*ru) and fmaf(b, ru, a*rd) and fmaf(ru, b-a, a) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        for (int i = 0; i < 4801; i++) {
            oL[i] = fmaf(aL[i], rd[i], bL[i] * ru[i]);
            oR[i] = fmaf(aR[i], rd[i], bR[i] * ru[i]);
        }
        cmp_r(w ? "CF2 fmaf(a,rd,b*ru)" : "CF1 fmaf(a,rd,b*ru)", rL, rR, oL, oR, 5120);

        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        for (int i = 0; i < 4801; i++) {
            oL[i] = fmaf(bL[i], ru[i], aL[i] * rd[i]);
            oR[i] = fmaf(bR[i], ru[i], aR[i] * rd[i]);
        }
        cmp_r(w ? "CF2 fmaf(b,ru,a*rd)" : "CF1 fmaf(b,ru,a*rd)", rL, rR, oL, oR, 5120);

        /* 7. Per-block vDSP_vramp: g starts at 0, updated each 512-block! */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        float *rub = a64(512), *rdb = a64(512);
        for (int pos = 0; pos < 5120; pos += 512) {
            int rem = 4801 - pos;
            int ncf = rem > 0 ? (512 < rem ? 512 : rem) : 0;
            if (ncf > 0) {
                float st = (float)pos * step;
                vDSP_vramp(&st, &step, rub, 1, ncf);
                for (int i = 0; i < ncf; i++) rdb[i] = 1.0f - rub[i];
                vDSP_vmma(aL+pos,1,rdb,1, bL+pos,1,rub,1, oL+pos,1,ncf);
                vDSP_vmma(aR+pos,1,rdb,1, bR+pos,1,rub,1, oR+pos,1,ncf);
            }
        }
        cmp_r(w ? "CF2 per-blk vramp(pos*step)+vmma" : "CF1 per-blk vramp(pos*step)+vmma", rL, rR, oL, oR, 5120);

        /* 8. Per-block vDSP_vramp with st = (float)pos / 4800.0f! */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        for (int pos = 0; pos < 5120; pos += 512) {
            int rem = 4801 - pos;
            int ncf = rem > 0 ? (512 < rem ? 512 : rem) : 0;
            if (ncf > 0) {
                float st = (float)pos / 4800.0f;
                vDSP_vramp(&st, &step, rub, 1, ncf);
                for (int i = 0; i < ncf; i++) rdb[i] = 1.0f - rub[i];
                vDSP_vmma(aL+pos,1,rdb,1, bL+pos,1,rub,1, oL+pos,1,ncf);
                vDSP_vmma(aR+pos,1,rdb,1, bR+pos,1,rub,1, oR+pos,1,ncf);
            }
        }
        cmp_r(w ? "CF2 per-blk vramp(pos/4800)+vmma" : "CF1 per-blk vramp(pos/4800)+vmma", rL, rR, oL, oR, 5120);

        /* 9. Per-block vDSP_vramp with chained st = rub[ncf-1] + step! */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        float st = 0.0f;
        for (int pos = 0; pos < 5120; pos += 512) {
            int rem = 4801 - pos;
            int ncf = rem > 0 ? (512 < rem ? 512 : rem) : 0;
            if (ncf > 0) {
                vDSP_vramp(&st, &step, rub, 1, ncf);
                st = rub[ncf - 1] + step;
                for (int i = 0; i < ncf; i++) rdb[i] = 1.0f - rub[i];
                vDSP_vmma(aL+pos,1,rdb,1, bL+pos,1,rub,1, oL+pos,1,ncf);
                vDSP_vmma(aR+pos,1,rdb,1, bR+pos,1,rub,1, oR+pos,1,ncf);
            }
        }
        cmp_r(w ? "CF2 per-blk chained vramp+vmma" : "CF1 per-blk chained vramp+vmma", rL, rR, oL, oR, 5120);
        free(rub); free(rdb);
    }
    fflush(stdout);
}
