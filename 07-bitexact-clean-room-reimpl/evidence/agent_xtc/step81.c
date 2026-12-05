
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


void crack_cf_final(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                    const float *inL, const float *inR, const float *refL, const float *refR) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yo1L[10240], yo1R[10240], yn1L[10240], yn1R[10240], yn2L[10240], yn2R[10240];
    run_conv_stream(hSo, hCo, inL, inR, yo1L, yo1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn1L, yn1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 5120);

    /* Inspect exact frames 4795..4805 (blk 9 where max_abs=2.98e-7!) */
    printf("=== Inspect CF1 blk 9 boundary (frames 4795..4805) ===\n");
    for (int i = 4795; i <= 4805; i++) {
        double g_obs = (fabsf(yn1L[i]-yo1L[i]) > 1e-4) ? (((double)refL[i]-yo1L[i])/(yn1L[i]-yo1L[i])) : -1.0;
        printf("  i=%4d: refL=%+.8f yoL=%+.8f ynL=%+.8f ref-yn=%+.2e g_obs=%.9f\n",
               i, refL[i], yo1L[i], yn1L[i], refL[i]-yn1L[i], g_obs);
    }

    /* Inspect exact frames 0..15 of CF1 (blk 0 where max_abs=1.14e-13!) */
    printf("\n=== Inspect CF1 blk 0 (frames 0..10) ===\n");
    for (int i = 0; i <= 10; i++) {
        printf("  i=%2d: inL=%+.3e refL=%+.9e yoL=%+.9e ynL=%+.9e ref-yo=%+.2e\n",
               i, inL[i], refL[i], yo1L[i], yn1L[i], refL[i]-yo1L[i]);
    }

    /* Inspect exact g_obs at i=100, 500, 1000, 1500, 2000, 2400, 3000, 3500, 4000, 4500, 4799! */
    float ru_vr[4801], zero=0.0f, step=1.0f/4800.0f;
    vDSP_vramp(&zero, &step, ru_vr, 1, 4801);
    printf("\n=== Exact g_obs vs vramp(0, 1/4800, 4801) across 0..4799 ===\n");
    int probes[] = {1200, 1500, 2000, 2400, 3000, 3600, 4000, 4500, 4790, 4798, 4799};
    for (int p = 0; p < 11; p++) {
        int i = probes[p];
        /* Find nearest sample within ±5 with |yn - yo| > 0.02 */
        int best = i;
        for (int k = i; k < i+10 && k < 4800; k++) if (fabsf(yn1L[k]-yo1L[k]) > fabsf(yn1L[best]-yo1L[best])) best = k;
        i = best;
        double g_obs = ((double)refL[i] - yo1L[i]) / (yn1L[i] - yo1L[i]);
        double g_ex = (double)i / 4800.0;
        printf("  i=%4d: g_obs=%.9f g_vramp=%.9f g_ex=%.9f | obs-vramp=%+.2e obs-ex=%+.2e |vramp-ex=%+.2e\n",
               i, g_obs, ru_vr[i], g_ex, g_obs-ru_vr[i], g_obs-g_ex, (double)ru_vr[i]-g_ex);
    }

    /* Test vDSP_vrvrs(ru) and 1-ru and vDSP_vmma(yn, ru, yo, rd) and vDSP_vramp(n=4800) with step=1/4799 and 1/4800! */
    printf("\n=== Test vDSP_vrvrs(ru), step=1/4799, 1/4800, vrampmul, etc. on CF1 & CF2 ===\n");
    const char *names[] = {
        "0: vramp(0, 1/4800, 4801), rd=1-ru, vmma(yo,rd,yn,ru)",
        "1: vramp(0, 1/4800, 4801), rd[i]=ru[4800-i] (vrvrs!), vmma(yo,rd,yn,ru)",
        "2: vramp(0, 1/4800, 4800), rd[i]=ru[4799-i] (vrvrs!), vmma(yo,rd,yn,ru)",
        "3: vramp(0, 1/4800, 4801), rd=1-ru, vmma(yn,ru,yo,rd) [swapped!]",
        "4: vramp(0, 1/4800, 4801), rd[i]=ru[4800-i], vmul+vmul+vadd",
        "5: vramp(0, 1/4800, 4801), rd=1-ru, ncf=4801 (incl 4800!)",
        "6: vramp(0, 1/4799, 4800), rd=1-ru, vmma",
        "7: vramp(0, 1/4800, 4801) -> ru[i+1] (1-based! g[0]=1/4800)",
        "8: 0.5*(1 - cos(pi*i/4800)) raised cosine? (check!)",
        "9: vramp(0, 1/4800, 4801), rd=1-ru, vDSP_vsadd(vneg(ru), 1) + vmma [64B aligned!]",
        "10: vDSP_vrampmul(yo, &sd, -1/4800) + vDSP_vrampmuladd(yn, &su, +1/4800) [SINGLE 4800 call!!]",
        "11: vDSP_vrampmul(yo, &sd, -1/4800) + vDSP_vrampmul(yn, &su, +1/4800) + vadd [SINGLE 4800 call!!]",
        "12: per-block vramp(0, 1/4800, 512) with start_up = (float)off/4800.0f, rd=1-ru, vmma",
        "13: per-block vramp(0, 1/4800, 512) with start_up = (float)off*step, rd=1-ru, vmma",
    };

    float *ru = a64(4801), *rd = a64(4801), *oL = a64(5120), *oR = a64(5120), *t1 = a64(5120), *t2 = a64(5120);
    for (int m = 0; m < 14; m++) {
        int eqs[2], mus[2]; float mxs[2];
        for (int cf = 0; cf < 2; cf++) {
            const float *yoL = cf ? (yn1L + 5120) : yo1L;
            const float *yoR = cf ? (yn1R + 5120) : yo1R;
            const float *ynL = cf ? (yn2L + 5120) : yn1L;
            const float *ynR = cf ? (yn2R + 5120) : yn1R;
            const float *rL  = cf ? (refL + 5120) : refL;
            const float *rR  = cf ? (refR + 5120) : refR;
            memcpy(oL, ynL, 5120*4); memcpy(oR, ynR, 5120*4);

            int ncf = (m == 5) ? 4801 : 4800;
            if (m == 6) {
                float s4799 = 1.0f / 4799.0f; vDSP_vramp(&zero, &s4799, ru, 1, 4800);
                for (int i=0;i<4800;i++) rd[i] = 1.0f - ru[i];
            } else if (m == 8) {
                for (int i=0;i<4800;i++) { ru[i] = 0.5f*(1.0f - cosf((float)M_PI*(float)i/4800.0f)); rd[i]=1.0f-ru[i]; }
            } else {
                vDSP_vramp(&zero, &step, ru, 1, 4801);
                if (m == 1 || m == 4) { for(int i=0;i<4801;i++) rd[i] = ru[4800-i]; }
                else if (m == 2) { for(int i=0;i<4800;i++) rd[i] = ru[4799-i]; }
                else if (m == 7) { memmove(ru, ru+1, 4800*4); for(int i=0;i<4800;i++) rd[i] = 1.0f - ru[i]; }
                else { for(int i=0;i<4801;i++) rd[i] = 1.0f - ru[i]; }
            }

            for (int ch = 0; ch < 2; ch++) {
                const float *yo = ch ? yoR : yoL;
                const float *yn = ch ? ynR : ynL;
                float *dst = ch ? oR : oL;
                if (m == 3) vDSP_vmma(yn, 1, ru, 1, yo, 1, rd, 1, dst, 1, ncf);
                else if (m == 4) { vDSP_vmul(yo,1,rd,1,t1,1,ncf); vDSP_vmul(yn,1,ru,1,t2,1,ncf); vDSP_vadd(t1,1,t2,1,dst,1,ncf); }
                else if (m == 10) {
                    float sd = 1.0f, su = 0.0f, ms = -step;
                    vDSP_vrampmul(yo, 1, &sd, &ms, dst, 1, ncf);
                    vDSP_vrampmuladd(yn, 1, &su, &step, dst, 1, ncf);
                } else if (m == 11) {
                    float sd = 1.0f, su = 0.0f, ms = -step;
                    vDSP_vrampmul(yo, 1, &sd, &ms, t1, 1, ncf);
                    vDSP_vrampmul(yn, 1, &su, &step, t2, 1, ncf);
                    vDSP_vadd(t1, 1, t2, 1, dst, 1, ncf);
                } else if (m == 12 || m == 13) {
                    for (int b = 0; b < 10; b++) {
                        int off = b*512, nb = (off+512<=4800)?512:(4800-off); if (nb<=0) continue;
                        float su = (m==12) ? ((float)off/4800.0f) : ((float)off*step);
                        vDSP_vramp(&su, &step, ru, 1, nb);
                        for(int i=0;i<nb;i++) rd[i] = 1.0f - ru[i];
                        vDSP_vmma(yo+off,1,rd,1,yn+off,1,ru,1,dst+off,1,nb);
                    }
                } else {
                    vDSP_vmma(yo, 1, rd, 1, yn, 1, ru, 1, dst, 1, ncf);
                }
            }
            int eq=0, mu=0; float mx=0;
            for (int i=0;i<5120;i++) for(int c=0;c<2;c++){
                float a = c ? rR[i] : rL[i], b = c ? oR[i] : oL[i];
                uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
                if (ua==ub) eq++;
                else { float d=fabsf(a-b); if(d>mx)mx=d; if((ua>>31)==(ub>>31)){int u=abs((int)ua-(int)ub); if(u>mu)mu=u;} }
            }
            eqs[cf]=eq; mus[cf]=mu; mxs[cf]=mx;
        }
        printf("  %-72s | CF1=%5d(u=%4d,%.1e) CF2=%5d(u=%2d,%.1e)\n",
               names[m], eqs[0], mus[0], mxs[0], eqs[1], mus[1], mxs[1]);
    }
    fflush(stdout);
}
