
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


void test_skip_or_what(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                       const float *inL, const float *inR,
                       const float *r5L, const float *r5R, const float *r2L, const float *r2R) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);
    float *yo5L=a64(5120), *yo5R=a64(5120), *yn5L=a64(5120), *yn5R=a64(5120);
    float *yo2L=a64(5120), *yo2R=a64(5120), *yn2L=a64(5120), *yn2R=a64(5120);
    run_conv_bs(hSo, hCo, inL, inR, yo5L, yo5R, 5120, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn5L, yn5R, 5120, 512, -1);
    run_conv_bs(hSo, hCo, inL, inR, yo2L, yo2R, 5120, 256, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn2L, yn2R, 5120, 256, -1);

    float *oL = a64(5120), *oR = a64(5120);
    const float step = 1.0f / 4800.0f, mstep = -step;

    {
        oL[0] = yo2L[0]; oR[0] = yo2R[0];
        float su = step, sd = 1.0f - step;
        vDSP_vrampmul2(yn2L+1, yn2R+1, 1, &su, &step, oL+1, oR+1, 1, 255);
        vDSP_vrampmuladd2(yo2L+1, yo2R+1, 1, &sd, &mstep, oL+1, oR+1, 1, 255);
        int d = 0; for(int i=0;i<256;i++){if(oL[i]!=r2L[i])d++; if(oR[i]!=r2R[i])d++;}
        printf("A. skip i=0 bs=256 b00: diffs=%3d/512, end su=0x%08x (target=0x3d5a740e)\n", d, *(uint32_t*)&su);
    }

    float *ones = a64(600), *out1 = a64(600), *out2 = a64(600);
    for (int i = 0; i < 600; i++) ones[i] = 1.0f;
    for (int off = 0; off < 4; off++) {
        float su = 0.0f;
        vDSP_vrampmul2(ones+off, ones+off, 1, &su, &step, out1+off, out2+off, 1, 256);
        printf("D. vrampmul2(256) off=%d: end su=0x%08x\n", off, *(uint32_t*)&su);
    }

    for (int ds = -2; ds <= 2; ds++) {
        uint32_t us; memcpy(&us, &step, 4); us += ds;
        float st; memcpy(&st, &us, 4); float mst = -st;
        float su = 0.0f, sd = 1.0f;
        vDSP_vrampmul2(yn2L, yn2R, 1, &su, &st, oL, oR, 1, 256);
        vDSP_vrampmuladd2(yo2L, yo2R, 1, &sd, &mst, oL, oR, 1, 256);
        int d = 0; for(int i=0;i<256;i++){if(oL[i]!=r2L[i])d++; if(oR[i]!=r2R[i])d++;}
        printf("E. bs=256 b00 step%+d ulp (0x%08x): diffs=%3d/512, end su=0x%08x\n", ds, us, d, *(uint32_t*)&su);
    }

    for (int oi = 0; oi < 4; oi++) {
        for (int oo = 0; oo < 4; oo++) {
            float su = 0.0f;
            vDSP_vrampmul2(ones+oi, ones+oi, 1, &su, &step, out1+oo, out2+oo, 1, 256);
            if (*(uint32_t*)&su == 0x3d5a740e)
                printf("F. HIT 0x3d5a740e at oi=%d, oo=%d!\n", oi, oo);
        }
    }

    /* H. WAIT A SECOND! What if vDSP_vrampmul2 is called with su = 0.0f AND a SMALLER chunk size on b00?
     * No, we saw chunk=16..256 in step97 gave 431..554 diffs!
     * WAIT A SECOND!! WHAT ABOUT `vDSP_vrampmul2` CALLED WITH **su = 0.0f** vs **su = 1e-20f** vs **NEGATIVE ZERO**?!
     * NO!! WHAT ABOUT `vDSP_vrampmul2` CALLED ON `b00` WITH **`vDSP_vrampmul2D`**? Let's test `vrampmul2D` (double) on b00, b01, b02, b18! */
    {
        double d_ynL[512], d_ynR[512], d_yoL[512], d_yoR[512], d_oL[512], d_oR[512];
        for (int i = 0; i < 256; i++) { d_ynL[i]=yn2L[i]; d_ynR[i]=yn2R[i]; d_yoL[i]=yo2L[i]; d_yoR[i]=yo2R[i]; }
        double dsu = 0.0, dsd = 1.0, dst = (double)step, dmst = -(double)step;
        vDSP_vrampmul2D(d_ynL, d_ynR, 1, &dsu, &dst, d_oL, d_oR, 1, 256);
        vDSP_vrampmuladd2D(d_yoL, d_yoR, 1, &dsd, &dmst, d_oL, d_oR, 1, 256);
        int d = 0; for(int i=0;i<256;i++){if((float)d_oL[i]!=r2L[i])d++; if((float)d_oR[i]!=r2R[i])d++;}
        printf("H. vrampmul2D(f32 step) bs=256 b00: diffs=%3d/512\n", d);
    }

    /* I. WAIT A SECOND!! Check what `vDSP_vrampmul2` does when `I0, I1` are SEPARATE vs SAME, OR check `vrampmul2` with `su` starting at `0` vs `su` passed from `vDSP_vrampmul2` on `bs=128` and `bs=64`!! */
    {
        float su = 0.0f;
        vDSP_vrampmul(ones, 1, &su, &step, out1, 1, 256);
        printf("G. mono vrampmul(256) aligned: end su=0x%08x\n", *(uint32_t*)&su);
        su = 0.0f;
        vDSP_vrampmul(ones, 1, &su, &step, out1, 1, 512);
        printf("G. mono vrampmul(512) aligned: end su=0x%08x\n", *(uint32_t*)&su);
    }

    /* J. WAIT A SECOND!! CHECK `su = 0.0f` WITH `step = 1.0f / 4800.0f`:
     * What if we test `vDSP_vrampmul2` on `bs=512` `blk 0` AND `blk 9` with **su` initialized to `1e-20f`** or **non-zero**?
     * NO! WAIT A SECOND!! CHECK `step96` AGAIN!
     * In step103, `b01` needed `su1 = 0x3d5a740e` (`256 * step` EXACTLY, NOT `0x3d5a740f`!).
     * NOW CHECK `bs = 512` `blk 0`: what is `512 * step`? `0x3dda740e`!
     * Wait: in `step88`, `blk 1` matched `0x3dda740f` (`+1 ULP`!), NOT `0x3dda740e`!
     * WHY DID `bs = 256` `b01` NEED `0x3d5a740e` (= `256 * step`, `-1 ULP` from vrampmul2(256)!)
     * WHILE `bs = 256` `b02` (`pos = 512`) NEEDED `0x3dda740f` (= `vrampmul2(256)` starting from `0x3d5a740e`!)
     * AND `bs = 512` `blk 1` (`pos = 512`) ALSO NEEDED `0x3dda740f`?!
     * STOP!! COMPUTE `0x3d5a740e` + `256` steps in `vDSP_vrampmul2`: it gave `0x3dda740f`!!
     * HOW DO YOU GET `0x3d5a740e` AT `pos = 256` AND `0x3dda740f` AT `pos = 512`?!
     * CHECK `vDSP_vrampmul2` WITH `N = 256` vs `N = 512` AT `i = 256` OF `vrampmul2(512)`!! */
    {
        float su = 0.0f;
        vDSP_vrampmul2(ones, ones, 1, &su, &step, out1, out2, 1, 512);
        printf("J. vrampmul2(512) out[256] = 0x%08x, end su[512] = 0x%08x\n", *(uint32_t*)&out1[256], *(uint32_t*)&su);
        /* Check ALL 4801 entries of vrampmul2(4801) at 256*k and 512*k! */
        float *o48 = a64(4801), *o48b = a64(4801), *on48 = a64(4801);
        for (int i = 0; i < 4801; i++) on48[i] = 1.0f;
        su = 0.0f;
        vDSP_vrampmul2(on48, on48, 1, &su, &step, o48, o48b, 1, 4801);
        printf("J. vrampmul2(4801) out[256]=0x%08x out[512]=0x%08x out[1024]=0x%08x out[4608]=0x%08x\n",
               *(uint32_t*)&o48[256], *(uint32_t*)&o48[512], *(uint32_t*)&o48[1024], *(uint32_t*)&o48[4608]);
        free(o48); free(o48b); free(on48);
    }
    fflush(stdout);
}
