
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


void test_bs256_ss(
    const float *W11r, const float *W11i, const float *W12r, const float *W12i,
    const float *inL, const float *inR, const float *refL, const float *refR,
    int n_frames, int bs
) {
    float hS[95], hC[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hS, hC);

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
    float *oL=(float*)malloc(n_frames*4), *oR=(float*)malloc(n_frames*4);
    int pos = 0;
    while (pos < n_frames) {
        int n = (n_frames - pos >= bs) ? bs : (n_frames - pos);
        int keep = 640 - n, roff = 512 - n;
        memmove(rL,rL+n,keep*4); memcpy(rL+keep,inL+pos,n*4);
        memmove(rR,rR+n,keep*4); memcpy(rR+keep,inR+pos,n*4);
        vDSP_ctoz((const DSPComplex*)rL,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XLr,XLi);
        vDSP_ctoz((const DSPComplex*)rR,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XRr,XRi);
        vDSP_zvmul(&XL,1,&HS,1,&Y,1,320,1); Yr[0]=XLr[0]*HSr[0]; Yi[0]=XLi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XR,1,&HC,1,&Y,1,320,1); Yr[0]=XRr[0]*HCr[0]; Yi[0]=XRi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1+roff,1,o2+roff,1,oL+pos,1,n);
        vDSP_zvmul(&XR,1,&HS,1,&Y,1,320,1); Yr[0]=XRr[0]*HSr[0]; Yi[0]=XRi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XL,1,&HC,1,&Y,1,320,1); Yr[0]=XLr[0]*HCr[0]; Yi[0]=XLi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1+roff,1,o2+roff,1,oR+pos,1,n);
        pos += n;
    }

    int diffs=0, mu=0, tot=(n_frames-10240)*2; float mx=0; double ss=0,sn=0;
    for (int i=10240; i<n_frames; i++) {
        const float r[2]={refL[i],refR[i]}, p[2]={oL[i],oR[i]};
        for (int c=0;c<2;c++) {
            double d=(double)r[c]-(double)p[c]; ss+=(double)r[c]*r[c]; sn+=d*d;
            uint32_t ua,ub; memcpy(&ua,&r[c],4); memcpy(&ub,&p[c],4);
            if(ua!=ub){ diffs++; float fd=fabsf(r[c]-p[c]); if(fd>mx)mx=fd; if((ua>>31)==(ub>>31)){int u=abs((int)ua-(int)ub); if(u>mu)mu=u;} }
        }
    }
    double snr = (sn>0) ? 10.0*log10(ss/sn) : 999.0;
    printf("  bs=%3d STEADY-STATE [10240..end] (%d floats): diffs=%d/%d max_ulp=%d max_abs=%.2e SNR=%.2f dB\n",
           bs, tot, diffs, tot, mu, mx, snr);
    free(oL); free(oR); free(rL); free(rR);
    free(tmp);free(xr);free(xi);free(XLr);free(XLi);free(XRr);free(XRi);
    free(Yr);free(Yi);free(yr);free(yi);free(o1);free(o2);free(HSr);free(HSi);free(HCr);free(HCi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
    fflush(stdout);
}
