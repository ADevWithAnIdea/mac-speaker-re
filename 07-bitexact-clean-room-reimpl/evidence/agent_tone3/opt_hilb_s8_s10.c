#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double sk(double u, double W) {
    if (u <= -0.5*W) return 0.0;
    if (u >=  0.5*W) return u;
    double t = u + 0.5*W;
    return (t*t)/(2.0*W);
}

/* Global buffers for fast evaluation */
static float *xin8, *xref8, *xin10, *xref10;
static double *sc8, *sc10, *bpL10, *bpR10;
static size_t nf8, nf10;
static float *gin_buf, *gout_buf;
static double clp[5];

static double eval_s8(const double p[4], int mode, double k_scale, int w_box, int init_zero_z, double *out_mx) {
    double pt_m = 0.44221925735473633, u = 0.25 / pt_m;
    double f0 = 400.0 * pow(374.1657409667969 / 400.0, u);
    double g_db = 18.0 + u * (8.0 - 18.0);
    double ratio = 2.5, thresh = -14.695173263549805, fs = 48000.0;
    double slope = 1.0 - 1.0/ratio, t_lo = thresh - g_db/slope;
    double G_max = pow(10.0, g_db/20.0);

    double ca[2], cb[2];
    for (int k=0;k<2;k++) {
        double fa = p[2*k], fb = p[2*k+1];
        if (mode == 0) {
            double ta = tan(M_PI*fa/fs), tb = tan(M_PI*fb/fs);
            ca[k] = (1-ta)/(1+ta); cb[k] = (1-tb)/(1+tb);
        } else {
            ca[k] = exp(-2*M_PI*fa/fs); cb[k] = exp(-2*M_PI*fb/fs);
        }
    }
    double xa[2]={0},ya[2]={0},xb[2]={0},yb[2]={0}, env2=0;
    float cur_gt = (float)G_max;
    for (size_t i = 0; i < nf8; i++) {
        double va = sc8[i], vb = sc8[i];
        for (int s=0;s<2;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
        for (int s=0;s<2;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
        env2 = 0.5*(va*va + vb*vb);
        if ((i & 15) == 0) {
            double lv = 10.0*log10(env2 + 1e-30) - 3.010299956639812;
            double cl = slope * (sk(thresh - lv, 4.0) - sk(t_lo - lv, 4.0));
            cur_gt = (float)pow(10.0, cl / 20.0);
        }
        gin_buf[i] = cur_gt;
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
    for (size_t pos = 0; pos < nf8; pos += 512) {
        size_t m = (pos+512<=nf8)?512:(nf8-pos);
        const float *pi[1]={gin_buf+pos}; float *po[1]={gout_buf+pos};
        vDSP_biquadm(st, pi, 1, po, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(st);

    double K = k_scale * 2.0 * M_PI * f0 / fs;
    double kp_old = K/G_max, kp_new = K/G_max, zLo=0, zRo=0, zLn=0, zRn=0;
    double g_ring[4096], g_sum=0; int g_idx=0, g_cnt=0;
    int xf_len = 961, xf_pos = 961; double inv_xf = 1.0/960.0;
    double sse=0, sig=0, mx=0;
    for (size_t pos = 0; pos < nf8; pos += 512) {
        size_t m = (pos+512<=nf8)?512:(nf8-pos);
        for (size_t k=0;k<m;k++){
            double gv = gout_buf[pos+k]; if (gv<0.2) gv=0.2;
            if (g_cnt<w_box){g_ring[g_idx]=gv; g_sum+=gv; g_cnt++;}
            else {g_sum+=gv-g_ring[g_idx]; g_ring[g_idx]=gv;}
            g_idx=(g_idx+1)%w_box;
        }
        if (xf_pos >= xf_len) {
            kp_new = K / (g_sum / (double)g_cnt);
            if (pos == 0) kp_old = kp_new;
            if (init_zero_z) { zLn = 0; zRn = 0; } else { zLn = zLo; zRn = zRo; }
            xf_pos = 0;
        }
        double pb0o=kp_old/(1+kp_old), pa1o=(kp_old-1)/(1+kp_old);
        double pb0n=kp_new/(1+kp_new), pa1n=(kp_new-1)/(1+kp_new);
        for (size_t k=0;k<m;k++){
            size_t i = pos + k;
            double xL = xin8[2*i], xR = xin8[2*i+1], G = gout_buf[i];
            double lo = pb0o*xL + zLo; zLo = pb0o*xL - pa1o*lo;
            double ro = pb0o*xR + zRo; zRo = pb0o*xR - pa1o*ro;
            double lL = lo, lR = ro;
            if (xf_pos < xf_len) {
                double ln = pb0n*xL + zLn; zLn = pb0n*xL - pa1n*ln;
                double rn = pb0n*xR + zRn; zRn = pb0n*xR - pa1n*rn;
                double uu = xf_pos * inv_xf, ww = uu*uu;
                lL = lo + ww*(ln - lo); lR = ro + ww*(rn - ro);
                xf_pos++;
                if (xf_pos == xf_len) { kp_old=kp_new; pb0o=pb0n; pa1o=pa1n; zLo=zLn; zRo=zRn; }
            }
            double oL = xL + (G-1.0)*lL, oR = xR + (G-1.0)*lR;
            if (i >= 4096) {
                double eL = oL - xref8[2*i], eR = oR - xref8[2*i+1];
                sse += eL*eL + eR*eR; sig += xref8[2*i]*xref8[2*i] + xref8[2*i+1]*xref8[2*i+1];
                if (fabs(eL)>mx) mx=fabs(eL); if (fabs(eR)>mx) mx=fabs(eR);
            }
        }
    }
    if (out_mx) *out_mx = mx;
    return 10.0 * log10(sig / sse);
}

static double eval_s10(const double p[4], int mode, double *out_mx) {
    double f0 = 206.54730224609375, g_db = -2.558959722518921, R = 2.5, T = -27.77104377746582, fs = 48000.0;
    double slope = 1.0 - 1.0/R, max_cut = fabs(g_db), t_hi = T + max_cut/slope;
    double ca[2], cb[2];
    for (int k=0;k<2;k++) {
        double fa = p[2*k], fb = p[2*k+1];
        if (mode == 0) { double ta = tan(M_PI*fa/fs), tb = tan(M_PI*fb/fs); ca[k]=(1-ta)/(1+ta); cb[k]=(1-tb)/(1+tb); }
        else { ca[k]=exp(-2*M_PI*fa/fs); cb[k]=exp(-2*M_PI*fb/fs); }
    }
    double xa[2]={0},ya[2]={0},xb[2]={0},yb[2]={0}, env2=0;
    float cur_gt = 1.0f;
    for (size_t i = 0; i < nf10; i++) {
        double va = sc10[i], vb = sc10[i];
        for (int s=0;s<2;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
        for (int s=0;s<2;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
        env2 = 0.5*(va*va + vb*vb);
        if ((i & 15) == 0) {
            double lv = 10.0*log10(env2 + 1e-30) - 3.010299956639812;
            double cl = slope * (sk(lv - T, 4.0) - sk(lv - t_hi, 4.0));
            cur_gt = (float)pow(10.0, -cl / 20.0);
        }
        gin_buf[i] = cur_gt;
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
    for (size_t pos = 0; pos < nf10; pos += 512) {
        size_t m = (pos+512<=nf10)?512:(nf10-pos);
        const float *pi[1]={gin_buf+pos}; float *po[1]={gout_buf+pos};
        vDSP_biquadm(st, pi, 1, po, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(st);
    double sse=0, sig=0, mx=0;
    for (size_t i = 4096; i < nf10; i++) {
        double g = gout_buf[i];
        double oL = xin10[2*i] + (g-1.0)*bpL10[i], oR = xin10[2*i+1] + (g-1.0)*bpR10[i];
        double eL = oL - xref10[2*i], eR = oR - xref10[2*i+1];
        sse += eL*eL + eR*eR; sig += xref10[2*i]*xref10[2*i] + xref10[2*i+1]*xref10[2*i+1];
        if (fabs(eL)>mx) mx=fabs(eL); if (fabs(eR)>mx) mx=fabs(eR);
    }
    if (out_mx) *out_mx = mx;
    return 10.0 * log10(sig / sse);
}

int main(void) {
    /* Load Slot 8 (v025, first 200k for fast opt, then eval full 613k!) */
    FILE *fi8 = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32", "rb");
    FILE *fr8 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v025_ref.f32", "rb");
    fseek(fr8, 0, SEEK_END); size_t full8 = ftell(fr8) / 8; rewind(fr8);
    nf8 = full8;
    xin8 = malloc(nf8*8); xref8 = malloc(nf8*8);
    fread(xin8, 4, nf8*2, fi8); fread(xref8, 4, nf8*2, fr8);
    fclose(fi8); fclose(fr8);

    double pt_m = 0.44221925735473633, u = 0.25 / pt_m;
    double f0_8 = 400.0 * pow(374.1657409667969 / 400.0, u), fs = 48000.0;
    double Ksc = tan(M_PI*f0_8/fs), dsc = 1.0 + Ksc/0.7071067811865476 + Ksc*Ksc;
    double sb0 = Ksc*Ksc/dsc, sb1 = 2*sb0, sb2 = sb0, sa1 = 2*(Ksc*Ksc-1)/dsc, sa2 = (1-Ksc/0.7071067811865476+Ksc*Ksc)/dsc;
    sc8 = malloc(nf8*sizeof(double));
    double sz1=0, sz2=0;
    for (size_t i=0;i<nf8;i++){double xs=(double)xin8[2*i]+(double)xin8[2*i+1]; double y=sb0*xs+sz1; sz1=sb1*xs-sa1*y+sz2; sz2=sb2*xs-sa2*y; sc8[i]=y;}

    /* Load Slot 10 (v100) */
    FILE *fi10 = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32", "rb");
    FILE *fr10 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s10_ref.f32", "rb");
    fseek(fr10, 0, SEEK_END); nf10 = ftell(fr10) / 8; rewind(fr10);
    xin10 = malloc(nf10*8); xref10 = malloc(nf10*8);
    fread(xin10, 4, nf10*2, fi10); fread(xref10, 4, nf10*2, fr10);
    fclose(fi10); fclose(fr10);
    double f0_10 = 206.54730224609375, Q10 = 3.0;
    double K10 = tan(M_PI*f0_10/fs), d10 = 1 + K10/Q10 + K10*K10;
    double b0_10=(K10/Q10)/d10, b2_10=-b0_10, a1_10=2*(K10*K10-1)/d10, a2_10=(1-K10/Q10+K10*K10)/d10;
    bpL10=malloc(nf10*sizeof(double)); bpR10=malloc(nf10*sizeof(double)); sc10=malloc(nf10*sizeof(double));
    double z1L=0,z2L=0,z1R=0,z2R=0,z1S=0,z2S=0;
    for (size_t i=0;i<nf10;i++){
        double xL=xin10[2*i], xR=xin10[2*i+1];
        double yL=b0_10*xL+z1L; z1L=-a1_10*yL+z2L; z2L=b2_10*xL-a2_10*yL; bpL10[i]=yL;
        double yR=b0_10*xR+z1R; z1R=-a1_10*yR+z2R; z2R=b2_10*xR-a2_10*yR; bpR10[i]=yR;
        double xs=xL+xR; double yS=b0_10*xs+z1S; z1S=-a1_10*yS+z2S; z2S=b2_10*xs-a2_10*yS; sc10[i]=yS;
    }

    gin_buf = malloc(nf8*sizeof(float)); gout_buf = malloc(nf8*sizeof(float));
    double Kl = tan(M_PI*20.0/fs), dl = 1 + Kl/0.651 + Kl*Kl;
    clp[0]=(float)(Kl*Kl/dl); clp[1]=(float)(2*Kl*Kl/dl); clp[2]=clp[0]; clp[3]=(float)(2*(Kl*Kl-1)/dl); clp[4]=(float)((1-Kl/0.651+Kl*Kl)/dl);

    /* 1. Optimize 4 independent poles on Slot 8 (first 200k frames for speed, then verify full 613k!) */
    nf8 = 200000;
    double p8[4] = {13.88, 48.6, 170.2, 596.0};
    double mx;
    double cur = eval_s8(p8, 0, 1.0, 1024, 0, &mx);
    double step = 0.25;
    for (int it = 0; it < 60; it++) {
        int imp = 0;
        for (int k = 0; k < 4; k++) {
            double o = p8[k];
            for (int s = -1; s <= 1; s += 2) {
                p8[k] = o * exp(s * step);
                if (p8[k] < 1.0 || p8[k] > 22000.0) { p8[k] = o; continue; }
                double v = eval_s8(p8, 0, 1.0, 1024, 0, NULL);
                if (v > cur) { cur = v; o = p8[k]; imp = 1; } else p8[k] = o;
            }
        }
        if (!imp) step *= 0.5;
        if (step < 1e-3) break;
    }
    nf8 = full8;
    double s8_full = eval_s8(p8, 0, 1.0, 1024, 0, &mx);
    printf("Slot 8 (f0=385.14) opt 4 poles: SNR=%.2f dB max=%.4e | p=[%.2f, %.2f, %.2f, %.2f] Hz (ratios: %.3f, %.3f, %.3f)\n",
           s8_full, mx, p8[0], p8[1], p8[2], p8[3], p8[1]/p8[0], p8[2]/p8[1], p8[3]/p8[2]);
    printf("   Slot 8 w_box & k_scale ablation on full 613k:\n");
    for (int wb = 0; wb < 4; wb++) {
        int wbs[4] = {512, 960, 1024, 1536};
        double v = eval_s8(p8, 0, 1.0, wbs[wb], 0, &mx);
        printf("     w_box=%4d: SNR=%.2f dB max=%.4e\n", wbs[wb], v, mx);
    }
    printf("     k_scale=0.9914: SNR=%.2f dB\n", eval_s8(p8, 0, 0.9914, 1024, 0, NULL));
    printf("     init_zero_z=1 : SNR=%.2f dB\n", eval_s8(p8, 0, 1.0, 1024, 1, NULL));

    /* 2. Optimize 4 independent poles on Slot 10 (f0 = 206.55 Hz)! */
    size_t full10 = nf10; nf10 = 200000;
    double p10[4] = {30.0, 100.0, 350.0, 1200.0};
    cur = eval_s10(p10, 0, &mx);
    step = 0.25;
    for (int it = 0; it < 60; it++) {
        int imp = 0;
        for (int k = 0; k < 4; k++) {
            double o = p10[k];
            for (int s = -1; s <= 1; s += 2) {
                p10[k] = o * exp(s * step);
                if (p10[k] < 1.0 || p10[k] > 22000.0) { p10[k] = o; continue; }
                double v = eval_s10(p10, 0, NULL);
                if (v > cur) { cur = v; o = p10[k]; imp = 1; } else p10[k] = o;
            }
        }
        if (!imp) step *= 0.5;
        if (step < 1e-3) break;
    }
    nf10 = full10;
    double s10_full = eval_s10(p10, 0, &mx);
    printf("\nSlot 10 (f0=206.55) opt 4 poles: SNR=%.2f dB max=%.4e | p=[%.2f, %.2f, %.2f, %.2f] Hz (p/f0=[%.3f, %.3f, %.3f, %.3f])\n",
           s10_full, mx, p10[0], p10[1], p10[2], p10[3], p10[0]/f0_10, p10[1]/f0_10, p10[2]/f0_10, p10[3]/f0_10);
    return 0;
}
