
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


void crack_ramp_exact(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                      const float *inL, const float *inR, const float *refL, const float *refR) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yo1L[10240], yo1R[10240], yn1L[10240], yn1R[10240], yn2L[10240], yn2R[10240];
    run_conv_stream(hSo, hCo, inL, inR, yo1L, yo1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn1L, yn1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 5120);

    float *ru_base = a64(5120), *rd_base = a64(5120), *oL = a64(5120), *oR = a64(5120);
    float zero = 0.0f, one = 1.0f, step = 1.0f / 4800.0f;

    /* Test:
     * 1. vDSP_vramp at offsets 0,1,2,3,4,8,12 floats!
     * 2. vDSP_vramp with step = nextafterf(step, 0) and nextafterf(step, 1)!
     * 3. vDSP_vgen(0, 1, 4801) at offsets 0..12!
     * 4. Custom 2-way / 4-way / 8-way / 16-way accumulation!
     * 5. Check ramp generated by 2-pole or 1-pole or piecewise!
     * 6. Check vDSP_vma(yn, ru, yo*rd) vs vDSP_vmma vs vDSP_vsbm!
     */
    printf("\n=== 2. Test vDSP_vramp / vDSP_vgen offsets & step ULP & K-way accum ===\n");
    int offs[] = {0, 1, 2, 3, 4, 8, 12};
    for (int oi = 0; oi < 7; oi++) {
        float *ru = ru_base + offs[oi], *rd = rd_base + offs[oi];
        vDSP_vramp(&zero, &step, ru, 1, 4801);
        for (int i=0;i<4801;i++) rd[i] = 1.0f - ru[i];
        memcpy(oL, yn1L, 5120*4); memcpy(oR, yn1R, 5120*4);
        vDSP_vmma(yo1L,1,rd,1,yn1L,1,ru,1,oL,1,4801);
        vDSP_vmma(yo1R,1,rd,1,yn1R,1,ru,1,oR,1,4801);
        int eq=0; float mx=0;
        for(int i=0;i<5120;i++) for(int c=0;c<2;c++){
            float a=c?refR[i]:refL[i], b=c?oR[i]:oL[i];
            uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
            if(ua==ub) eq++; float d=fabsf(a-b); if(d>mx)mx=d;
        }
        printf("  vramp off=%2d floats | ru[4800]=%.9f | CF1 eq=%5d/10240 mx=%.2e\n", offs[oi], ru[4800], eq, mx);
    }

    /* Check K-way SIMD accumulation (K = 1, 2, 4, 8, 16) AND ramp = vDSP_vgen(0, 1, 4801) with different blends! */
    int Ks[] = {2, 4, 8, 16, 32};
    for (int ki = 0; ki < 5; ki++) {
        int K = Ks[ki];
        float *ru = ru_base, *rd = rd_base;
        for (int j = 0; j < K; j++) ru[j] = (float)j * step;
        float kstep = (float)K * step;
        for (int i = K; i < 4801; i++) ru[i] = ru[i - K] + kstep;
        for (int i = 0; i < 4801; i++) rd[i] = 1.0f - ru[i];
        memcpy(oL, yn1L, 5120*4); memcpy(oR, yn1R, 5120*4);
        vDSP_vmma(yo1L,1,rd,1,yn1L,1,ru,1,oL,1,4801);
        vDSP_vmma(yo1R,1,rd,1,yn1R,1,ru,1,oR,1,4801);
        int eq1=0; float mx1=0;
        for(int i=0;i<5120;i++) for(int c=0;c<2;c++){
            float a=c?refR[i]:refL[i], b=c?oR[i]:oL[i];
            uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
            if(ua==ub) eq1++; float d=fabsf(a-b); if(d>mx1)mx1=d;
        }
        printf("  K=%2d-way accum      | ru[4800]=%.9f | CF1 eq=%5d/10240 mx=%.2e\n", K, ru[4800], eq1, mx1);
    }

    /* WAIT A SECOND! Check step = nextafterf(1/4800, 0) (1 ULP smaller!) with i*step AND vramp! */
    float step_dn = nextafterf(step, 0.0f);
    float step_up = nextafterf(step, 1.0f);
    float steps[3] = {step_dn, step, step_up};
    for (int si = 0; si < 3; si++) {
        float *ru = ru_base, *rd = rd_base;
        for (int i=0;i<4801;i++) { ru[i] = (float)i * steps[si]; rd[i] = 1.0f - ru[i]; }
        memcpy(oL, yn1L, 5120*4); memcpy(oR, yn1R, 5120*4);
        vDSP_vmma(yo1L,1,rd,1,yn1L,1,ru,1,oL,1,4801);
        vDSP_vmma(yo1R,1,rd,1,yn1R,1,ru,1,oR,1,4801);
        int eq1=0; float mx1=0;
        for(int i=0;i<5120;i++) for(int c=0;c<2;c++){
            float a=c?refR[i]:refL[i], b=c?oR[i]:oL[i];
            uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
            if(ua==ub) eq1++; float d=fabsf(a-b); if(d>mx1)mx1=d;
        }
        printf("  i * step(%+d ULP)    | ru[4800]=%.9f | CF1 eq=%5d/10240 mx=%.2e\n", si-1, ru[4800], eq1, mx1);
    }

    /* Check: What if ru[i] = 1.0f - rd[i] where rd = vDSP_vramp(1.0f, -1/4800, 4801)!! (REVERSED: rd is the vramp, ru = 1 - rd!!) */
    {
        float *ru = ru_base, *rd = rd_base, mstep = -step;
        vDSP_vramp(&one, &mstep, rd, 1, 4801);
        for (int i=0;i<4801;i++) ru[i] = 1.0f - rd[i];
        memcpy(oL, yn1L, 5120*4); memcpy(oR, yn1R, 5120*4);
        vDSP_vmma(yo1L,1,rd,1,yn1L,1,ru,1,oL,1,4801);
        vDSP_vmma(yo1R,1,rd,1,yn1R,1,ru,1,oR,1,4801);
        int eq1=0; float mx1=0;
        for(int i=0;i<5120;i++) for(int c=0;c<2;c++){
            float a=c?refR[i]:refL[i], b=c?oR[i]:oL[i];
            uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
            if(ua==ub) eq1++; float d=fabsf(a-b); if(d>mx1)mx1=d;
        }
        printf("  rd=vramp(1,-step), ru=1-rd | ru[4800]=%.9f | CF1 eq=%5d/10240 mx=%.2e\n", ru[4800], eq1, mx1);

        /* Also test vmul + vmul + vadd AND CF2! */
        memcpy(oL, yn2L+5120, 5120*4); memcpy(oR, yn2R+5120, 5120*4);
        vDSP_vmma(yn1L+5120,1,rd,1,yn2L+5120,1,ru,1,oL,1,4801);
        vDSP_vmma(yn1R+5120,1,rd,1,yn2R+5120,1,ru,1,oR,1,4801);
        int eq2=0; float mx2=0;
        for(int i=0;i<5120;i++) for(int c=0;c<2;c++){
            float a=c?refR[5120+i]:refL[5120+i], b=c?oR[i]:oL[i];
            uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
            if(ua==ub) eq2++; float d=fabsf(a-b); if(d>mx2)mx2=d;
        }
        printf("  rd=vramp(1,-step), ru=1-rd | CF2 eq=%5d/10240 mx=%.2e\n", eq2, mx2);

        /* Also test rd=vgen(1, 0, 4801), ru=1-rd! */
        vDSP_vgen(&one, &zero, rd, 1, 4801);
        for (int i=0;i<4801;i++) ru[i] = 1.0f - rd[i];
        memcpy(oL, yn1L, 5120*4); memcpy(oR, yn1R, 5120*4);
        vDSP_vmma(yo1L,1,rd,1,yn1L,1,ru,1,oL,1,4801);
        vDSP_vmma(yo1R,1,rd,1,yn1R,1,ru,1,oR,1,4801);
        eq1=0; mx1=0;
        for(int i=0;i<5120;i++) for(int c=0;c<2;c++){
            float a=c?refR[i]:refL[i], b=c?oR[i]:oL[i];
            uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
            if(ua==ub) eq1++; float d=fabsf(a-b); if(d>mx1)mx1=d;
        }
        printf("  rd=vgen(1,0,4801), ru=1-rd | ru[4800]=%.9f | CF1 eq=%5d/10240 mx=%.2e\n", ru[4800], eq1, mx1);
    }

    /* Check: What if ru[i] = ru[i-1] + step in DOUBLE, no wait - double doesn't drift -7.5e-7!
     * WAIT A SECOND! What DOES have ru[4800] = 0.999999247 (1 - 7.53e-7)?!
     * Check 1.0f - (float)(4800 * (-1/4800))! Print rd_vramp[4800] and ru_vramp[4800]! */
    {
        float mstep = -step;
        vDSP_vramp(&one, &mstep, rd_base, 1, 4801);
        vDSP_vramp(&zero, &step, ru_base, 1, 4801);
        printf("  Compare at 4800: ru_vramp=%.9f (1-ru=%.2e) | 1-rd_vramp=%.9f (rd=%.2e)\n",
               ru_base[4800], 1.0f-ru_base[4800], 1.0f-rd_base[4800], rd_base[4800]);
    }
    fflush(stdout);
}
