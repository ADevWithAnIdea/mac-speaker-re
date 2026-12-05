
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


static void cmp_region(const char *tag, const float *rL, const float *rR, const float *oL, const float *oR, int n) {
    int eq = 0; float mx = 0.0f; uint32_t mu = 0;
    for (int i = 0; i < n; i++) for (int c = 0; c < 2; c++) {
        float a = c ? rR[i] : rL[i], b = c ? oR[i] : oL[i];
        uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
        if (ua == ub) eq++;
        else {
            uint32_t u = (ua > ub) ? (ua - ub) : (ub - ua);
            if (u > mu) mu = u;
        }
        float d = fabsf(a - b); if (d > mx) mx = d;
    }
    printf("  %-46s eq=%5d/%5d max_ulp=%4u max_abs=%.2e\n", tag, eq, 2*n, mu, mx);
}

void test_vrampmul(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                   const float *inL, const float *inR, const float *refL, const float *refR) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yo1L[10240], yo1R[10240], yn1L[10240], yn1R[10240], yn2L[10240], yn2R[10240];
    run_conv_stream(hSo, hCo, inL, inR, yo1L, yo1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn1L, yn1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 5120);

    float oL[5120], oR[5120], t1L[5120], t1R[5120];
    const float step = 1.0f / 4800.0f;
    const float mstep = -step;

    for (int mode = 0; mode < 8; mode++) {
        /* Test on CF1 (0..5119) and CF2 (5120..10239) in 512-sample blocks */
        for (int which = 0; which < 2; which++) {
            const float *aL = which ? (yn1L + 5120) : yo1L;
            const float *aR = which ? (yn1R + 5120) : yo1R;
            const float *bL = which ? (yn2L + 5120) : yn1L;
            const float *bR = which ? (yn2R + 5120) : yn1R;
            const float *rL = which ? (refL + 5120) : refL;
            const float *rR = which ? (refR + 5120) : refR;

            float gu = 0.0f, gd = 1.0f;
            float guL = 0.0f, guR = 0.0f, gdL = 1.0f, gdR = 1.0f;
            int cf_len = (mode >= 4) ? 4800 : 4801;
            int m = mode % 4;
            int pos = 0;
            while (pos < 5120) {
                int n = 512;
                int rem = cf_len - pos;
                int ncf = (rem > 0) ? (n < rem ? n : rem) : 0;
                if (ncf > 0) {
                    if (m == 0) {
                        /* vrampmul(old, gd, -step) + vrampmuladd(new, gu, +step) per channel */
                        vDSP_vrampmul(aL + pos, 1, &gdL, &mstep, oL + pos, 1, ncf);
                        vDSP_vrampmuladd(bL + pos, 1, &guL, &step, oL + pos, 1, ncf);
                        vDSP_vrampmul(aR + pos, 1, &gdR, &mstep, oR + pos, 1, ncf);
                        vDSP_vrampmuladd(bR + pos, 1, &guR, &step, oR + pos, 1, ncf);
                    } else if (m == 1) {
                        /* vrampmul(new, gu, +step) + vrampmuladd(old, gd, -step) per channel */
                        vDSP_vrampmul(bL + pos, 1, &guL, &step, oL + pos, 1, ncf);
                        vDSP_vrampmuladd(aL + pos, 1, &gdL, &mstep, oL + pos, 1, ncf);
                        vDSP_vrampmul(bR + pos, 1, &guR, &step, oR + pos, 1, ncf);
                        vDSP_vrampmuladd(aR + pos, 1, &gdR, &mstep, oR + pos, 1, ncf);
                    } else if (m == 2) {
                        /* vrampmul2(old, gd, -step) + vrampmuladd2(new, gu, +step) */
                        vDSP_vrampmul2(aL + pos, aR + pos, 1, &gd, &mstep, oL + pos, oR + pos, 1, ncf);
                        vDSP_vrampmuladd2(bL + pos, bR + pos, 1, &gu, &step, oL + pos, oR + pos, 1, ncf);
                    } else if (m == 3) {
                        /* vrampmul2(new, gu, +step) + vrampmuladd2(old, gd, -step) */
                        vDSP_vrampmul2(bL + pos, bR + pos, 1, &gu, &step, oL + pos, oR + pos, 1, ncf);
                        vDSP_vrampmuladd2(aL + pos, aR + pos, 1, &gd, &mstep, oL + pos, oR + pos, 1, ncf);
                    }
                }
                if (ncf < n) {
                    memcpy(oL + pos + ncf, bL + pos + ncf, (n - ncf) * 4);
                    memcpy(oR + pos + ncf, bR + pos + ncf, (n - ncf) * 4);
                }
                pos += n;
            }
            char tag[64];
            snprintf(tag, sizeof(tag), "%s len=%d m=%d", which ? "CF2" : "CF1", cf_len, m);
            cmp_region(tag, rL, rR, oL, oR, 5120);
        }
    }

    /* Also test: single-block vrampmul (not chunked) and vrampmul + vrampmul + vadd AND scalar loop! */
    for (int which = 0; which < 2; which++) {
        const float *aL = which ? (yn1L + 5120) : yo1L;
        const float *aR = which ? (yn1R + 5120) : yo1R;
        const float *bL = which ? (yn2L + 5120) : yn1L;
        const float *bR = which ? (yn2R + 5120) : yn1R;
        const float *rL = which ? (refL + 5120) : refL;
        const float *rR = which ? (refR + 5120) : refR;

        /* vrampmul(old) + vrampmul(new) + vDSP_vadd */
        float guL = 0.0f, guR = 0.0f, gdL = 1.0f, gdR = 1.0f;
        for (int pos = 0; pos < 5120; pos += 512) {
            int rem = 4801 - pos;
            int ncf = (rem > 0) ? (512 < rem ? 512 : rem) : 0;
            if (ncf > 0) {
                vDSP_vrampmul(aL + pos, 1, &gdL, &mstep, oL + pos, 1, ncf);
                vDSP_vrampmul(bL + pos, 1, &guL, &step, t1L + pos, 1, ncf);
                vDSP_vadd(oL + pos, 1, t1L + pos, 1, oL + pos, 1, ncf);
                vDSP_vrampmul(aR + pos, 1, &gdR, &mstep, oR + pos, 1, ncf);
                vDSP_vrampmul(bR + pos, 1, &guR, &step, t1R + pos, 1, ncf);
                vDSP_vadd(oR + pos, 1, t1R + pos, 1, oR + pos, 1, ncf);
            }
            if (ncf < 512) {
                memcpy(oL + pos + ncf, bL + pos + ncf, (512 - ncf) * 4);
                memcpy(oR + pos + ncf, bR + pos + ncf, (512 - ncf) * 4);
            }
        }
        cmp_region(which ? "CF2 vrampmul+vrampmul+vadd" : "CF1 vrampmul+vrampmul+vadd", rL, rR, oL, oR, 5120);

        /* Scalar: g = 0; for i=0..4800: o = (1-g)*a + g*b; g += step; (non-FMA) */
        float g = 0.0f;
        for (int i = 0; i < 5120; i++) {
            if (i <= 4800) {
                float d = 1.0f - g;
                oL[i] = d * aL[i] + g * bL[i];
                oR[i] = d * aR[i] + g * bR[i];
                g += step;
            } else {
                oL[i] = bL[i]; oR[i] = bR[i];
            }
        }
        cmp_region(which ? "CF2 scalar g+=step (1-g)*a+g*b" : "CF1 scalar g+=step (1-g)*a+g*b", rL, rR, oL, oR, 5120);

        /* Scalar: g = 0; for i=0..4800: o = a + g*(b - a); g += step; */
        g = 0.0f;
        for (int i = 0; i < 5120; i++) {
            if (i <= 4800) {
                oL[i] = aL[i] + g * (bL[i] - aL[i]);
                oR[i] = aR[i] + g * (bR[i] - aR[i]);
                g += step;
            } else {
                oL[i] = bL[i]; oR[i] = bR[i];
            }
        }
        cmp_region(which ? "CF2 scalar g+=step a+g*(b-a)" : "CF1 scalar g+=step a+g*(b-a)", rL, rR, oL, oR, 5120);
    }
    fflush(stdout);
}
