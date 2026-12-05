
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


static void run_conv_bs(const float *hS, const float *hC, const float *inL, const float *inR,
                        float *oL, float *oR, int nframes, int bs, int reset_at) {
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
    for (int pos = 0; pos < nframes; pos += bs) {
        if (pos == reset_at) { memset(rL, 0, 640*4); memset(rR, 0, 640*4); }
        int n = (nframes - pos < bs) ? (nframes - pos) : bs;
        int keep = 640 - n, roff = 512 - n;
        memmove(rL, rL + n, keep * 4); memcpy(rL + keep, inL + pos, n * 4);
        memmove(rR, rR + n, keep * 4); memcpy(rR + keep, inR + pos, n * 4);
        vDSP_ctoz((const DSPComplex*)rL,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XLr,XLi);
        vDSP_ctoz((const DSPComplex*)rR,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XRr,XRi);
        vDSP_zvmul(&XL,1,&HS,1,&Y,1,320,1); Yr[0]=XLr[0]*HSr[0]; Yi[0]=XLi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XR,1,&HC,1,&Y,1,320,1); Yr[0]=XRr[0]*HCr[0]; Yi[0]=XRi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1+roff,1,o2+roff,1,oL+pos,1,n);
        vDSP_zvmul(&XR,1,&HS,1,&Y,1,320,1); Yr[0]=XRr[0]*HSr[0]; Yi[0]=XRi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XL,1,&HC,1,&Y,1,320,1); Yr[0]=XLr[0]*HCr[0]; Yi[0]=XLi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1+roff,1,o2+roff,1,oR+pos,1,n);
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
    printf("  %-52s eq=%5d/%5d first=%4d max_ulp=%4u max_abs=%.2e\n", tag, eq, 2*n, first_i, mu, mx);
}


void test_vsub_vrampmuladd(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                           const float *inL, const float *inR,
                           const float *ref5L, const float *ref5R,
                           const float *ref2L, const float *ref2R) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yo5L[10240], yo5R[10240], yn5L[10240], yn5R[10240], yn5_2L[10240], yn5_2R[10240];
    run_conv_bs(hSo, hCo, inL, inR, yo5L, yo5R, 10240, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn5L, yn5R, 10240, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn5_2L, yn5_2R, 10240, 512, 5120);

    float yo2L[10240], yo2R[10240], yn2L[10240], yn2R[10240], yn2_2L[10240], yn2_2R[10240];
    run_conv_bs(hSo, hCo, inL, inR, yo2L, yo2R, 10240, 256, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 256, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn2_2L, yn2_2R, 10240, 256, 4864);

    float *oL = a64(10240), *oR = a64(10240), *dL = a64(512), *dR = a64(512), *tL = a64(512), *tR = a64(512);
    const float step = 1.0f / 4800.0f, mstep = -step;

    for (int test = 0; test < 3; test++) {
        int bs = (test == 2) ? 256 : 512;
        int lim = (test == 2) ? 4864 : 5120;
        const float *aL = (test == 0) ? yo5L : ((test == 1) ? yn5L+5120 : yo2L);
        const float *aR = (test == 0) ? yo5R : ((test == 1) ? yn5R+5120 : yo2R);
        const float *bL = (test == 0) ? yn5L : ((test == 1) ? yn5_2L+5120 : yn2L);
        const float *bR = (test == 0) ? yn5R : ((test == 1) ? yn5_2R+5120 : yn2R);
        const float *rL = (test == 0) ? ref5L : ((test == 1) ? ref5L+5120 : ref2L);
        const float *rR = (test == 0) ? ref5R : ((test == 1) ? ref5R+5120 : ref2R);
        printf("\n=== test=%d (bs=%d %s) ===\n", test, bs, test==0?"CF1 bs512":(test==1?"CF2 bs512":"CF1 bs256"));

        /* M0: vsub(a,b) + vrampmuladd(diff, &g, +step, a) per-ch */
        {
            float gL = 0.0f, gR = 0.0f;
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vsub(aL+pos, 1, bL+pos, 1, dL, 1, ncf);
                    memcpy(oL+pos, aL+pos, ncf*4);
                    vDSP_vrampmuladd(dL, 1, &gL, &step, oL+pos, 1, ncf);
                    vDSP_vsub(aR+pos, 1, bR+pos, 1, dR, 1, ncf);
                    memcpy(oR+pos, aR+pos, ncf*4);
                    vDSP_vrampmuladd(dR, 1, &gR, &step, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M0: vsub + vrampmuladd (a + g*(b-a))", rL, rR, oL, oR, lim);
        }

        /* M1: vsub(a,b) + vrampmuladd2 (stereo) */
        {
            float g = 0.0f;
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vsub(aL+pos, 1, bL+pos, 1, dL, 1, ncf);
                    vDSP_vsub(aR+pos, 1, bR+pos, 1, dR, 1, ncf);
                    memcpy(oL+pos, aL+pos, ncf*4);
                    memcpy(oR+pos, aR+pos, ncf*4);
                    vDSP_vrampmuladd2(dL, dR, 1, &g, &step, oL+pos, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M1: vsub + vrampmuladd2 (a + g*(b-a))", rL, rR, oL, oR, lim);
        }

        /* M2: vsub(a,b) + vrampmul + vadd (non-FMA!) */
        {
            float gL = 0.0f, gR = 0.0f;
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vsub(aL+pos, 1, bL+pos, 1, dL, 1, ncf);
                    vDSP_vrampmul(dL, 1, &gL, &step, tL, 1, ncf);
                    vDSP_vadd(aL+pos, 1, tL, 1, oL+pos, 1, ncf);
                    vDSP_vsub(aR+pos, 1, bR+pos, 1, dR, 1, ncf);
                    vDSP_vrampmul(dR, 1, &gR, &step, tR, 1, ncf);
                    vDSP_vadd(aR+pos, 1, tR, 1, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M2: vsub + vrampmul + vadd", rL, rR, oL, oR, lim);
        }

        /* M3: vsub(a,b) + vrampmul2 + vadd (stereo non-FMA!) */
        {
            float g = 0.0f;
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vsub(aL+pos, 1, bL+pos, 1, dL, 1, ncf);
                    vDSP_vsub(aR+pos, 1, bR+pos, 1, dR, 1, ncf);
                    vDSP_vrampmul2(dL, dR, 1, &g, &step, tL, tR, 1, ncf);
                    vDSP_vadd(aL+pos, 1, tL, 1, oL+pos, 1, ncf);
                    vDSP_vadd(aR+pos, 1, tR, 1, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M3: vsub + vrampmul2 + vadd", rL, rR, oL, oR, lim);
        }

        /* M4: vsub(b, a) = a - b, then b + (1-g)*(a-b) via vrampmuladd(d, &gd, -step, b) */
        {
            float g = 1.0f;
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vsub(bL+pos, 1, aL+pos, 1, dL, 1, ncf);
                    vDSP_vsub(bR+pos, 1, aR+pos, 1, dR, 1, ncf);
                    memcpy(oL+pos, bL+pos, ncf*4);
                    memcpy(oR+pos, bR+pos, ncf*4);
                    vDSP_vrampmuladd2(dL, dR, 1, &g, &mstep, oL+pos, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M4: vsub(b,a) + vrampmuladd2(1,-s) + b", rL, rR, oL, oR, lim);
        }

        /* M5: vramp(n+1) + vsub + vma (a + ru*(b-a)) */
        {
            float su = 0.0f; float *rub = a64(516);
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vramp(&su, &step, rub, 1, ncf + 1); su = rub[ncf];
                    vDSP_vsub(aL+pos, 1, bL+pos, 1, dL, 1, ncf);
                    vDSP_vma(dL, 1, rub, 1, aL+pos, 1, oL+pos, 1, ncf);
                    vDSP_vsub(aR+pos, 1, bR+pos, 1, dR, 1, ncf);
                    vDSP_vma(dR, 1, rub, 1, aR+pos, 1, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M5: vramp(n+1) + vsub + vma (a+ru*(b-a))", rL, rR, oL, oR, lim);
            free(rub);
        }
    }
    fflush(stdout);
}
