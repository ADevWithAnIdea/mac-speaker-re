#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double sp(double x, double k) {
    double u = x / k;
    if (u > 30.0) return x;
    if (u < -30.0) return 0.0;
    return k * log1p(exp(u));
}
static double sk_q(double u, double W) {
    if (u <= -0.5*W) return 0.0;
    if (u >=  0.5*W) return u;
    double t = u + 0.5*W;
    return (t*t)/(2.0*W);
}
static double sk_c(double u, double W) {
    if (u <= -0.5*W) return 0.0;
    if (u >=  0.5*W) return u;
    double t = (u + 0.5*W) / W;
    return W * (t*t*t - 0.5*t*t*t*t);
}

/* Tone1 Slot 0 HP3 @ 90 Hz exact design (same as stage08_tone3.c) */
static void run_hp3(const float *in2, float *out2, size_t nf, double fs) {
    double K = tan(M_PI * 90.0 / fs);
    /* Sec 0: 1st-order HP1 */
    double d1 = 1.0 + K;
    double c0[5] = {1.0/d1, -1.0/d1, 0.0, (K - 1.0)/d1, 0.0};
    /* Sec 1: 2nd-order HP2 with cos(pi/3) = 0.5 => 2*cos = 1.0 */
    double d2 = 1.0 + K + K*K;
    double c1[5] = {1.0/d2, -2.0/d2, 1.0/d2, 2.0*(K*K - 1.0)/d2, (1.0 - K + K*K)/d2};
    double coeffs[20];
    for (int ch = 0; ch < 2; ch++) {
        for (int k = 0; k < 5; k++) coeffs[ch*5 + k] = c0[k];
        for (int k = 0; k < 5; k++) coeffs[10 + ch*5 + k] = c1[k];
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(coeffs, 2, 2);
    float *L = malloc(nf*4), *R = malloc(nf*4), *oL = malloc(nf*4), *oR = malloc(nf*4);
    for (size_t i = 0; i < nf; i++) { L[i] = in2[2*i]; R[i] = in2[2*i+1]; }
    for (size_t pos = 0; pos < nf; pos += 512) {
        size_t m = (pos+512<=nf)?512:(nf-pos);
        const float *ins[2] = {L+pos, R+pos}; float *outs[2] = {oL+pos, oR+pos};
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(st);
    for (size_t i = 0; i < nf; i++) { out2[2*i] = oL[i]; out2[2*i+1] = oR[i]; }
    free(L); free(R); free(oL); free(oR);
}

static double eval_ar1(const float *xin, const float *xref, size_t nf,
                       double f0, double Q, double g_db, double R, double T,
                       double att_ms, double rel_ms, double Q_lp, int kmode, double W, double *out_mx) {
    double fs = 48000.0;
    double K = tan(M_PI*f0/fs), d = 1 + K/Q + K*K;
    double b0=(K/Q)/d, b2=-b0, a1=2*(K*K-1)/d, a2=(1-K/Q+K*K)/d;
    double Kl = tan(M_PI*20.0/fs), dl = 1 + Kl/Q_lp + Kl*Kl;
    double clp[5] = {(float)(Kl*Kl/dl),(float)(2*Kl*Kl/dl),(float)(Kl*Kl/dl),(float)(2*(Kl*Kl-1)/dl),(float)((1-Kl/Q_lp+Kl*Kl)/dl)};
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);

    double dt = 512.0 / fs;
    double a_att = exp(-dt / (att_ms*1e-3)), a_rel = exp(-dt / (rel_ms*1e-3));
    double env = 0.0, slope = 1.0 - 1.0/R, max_cut = fabs(g_db), t_hi = T + max_cut/slope;
    double z1S=0,z2S=0,z1L=0,z2L=0,z1R=0,z2R=0;
    double sse=0, sig=0, mx=0;
    float gin[512], gout[512];
    for(size_t pos=0; pos<nf; pos+=512) {
        size_t m = (pos+512<=nf)?512:(nf-pos);
        double acc = 0.0;
        for(size_t k=0;k<m;k++){
            double xs = (double)xin[2*(pos+k)] + (double)xin[2*(pos+k)+1];
            double y = b0*xs + z1S; z1S = -a1*y + z2S; z2S = b2*xs - a2*y;
            acc += y*y;
        }
        double rms = sqrt(acc / (double)m);
        if (rms > env) env = a_att*env + (1-a_att)*rms;
        else           env = a_rel*env + (1-a_rel)*rms;
        double lv = 20*log10(env + 1e-30) - 3.010299956639812;
        double cl = 0;
        if (kmode == 0) { double c = slope*sp(lv-T, 0.60); cl = max_cut - sp(max_cut-c, 0.30); }
        else if (kmode == 1) cl = slope*(sk_q(lv-T, W) - sk_q(lv-t_hi, W));
        else if (kmode == 2) cl = slope*(sk_c(lv-T, W) - sk_c(lv-t_hi, W));
        float gt = (float)pow(10.0, -cl/20.0);
        for(size_t k=0;k<m;k++) gin[k] = gt;
        const float *pi[1]={gin}; float *po[1]={gout};
        vDSP_biquadm(st, pi, 1, po, 1, (vDSP_Length)m);
        for(size_t k=0;k<m;k++){
            size_t i = pos+k;
            double xL=xin[2*i], xR=xin[2*i+1], gl=gout[k];
            double yL=b0*xL+z1L; z1L=-a1*yL+z2L; z2L=b2*xL-a2*yL;
            double yR=b0*xR+z1R; z1R=-a1*yR+z2R; z2R=b2*xR-a2*yR;
            double oL = xL + (gl-1)*yL, oR = xR + (gl-1)*yR;
            double eL = oL - xref[2*i], eR = oR - xref[2*i+1];
            sse += eL*eL + eR*eR; sig += xref[2*i]*xref[2*i] + xref[2*i+1]*xref[2*i+1];
            if(fabs(eL)>mx)mx=fabs(eL); if(fabs(eR)>mx)mx=fabs(eR);
        }
    }
    vDSP_biquadm_DestroySetup(st);
    if(out_mx)*out_mx=mx;
    return 10*log10(sig/sse);
}

int main(void) {
    const char *trks[5] = {"system_sounds_v100_Poff", "music_synth_v100_Poff", "speech_v100_Poff", "step_transients_v100_Poff", "stepped_pink_v100_Pdef"};
    float *t1_in[5], *t1_ref[5]; size_t t1_nf[5];
    for(int t=0;t<5;t++){
        char p1[256], p2[256];
        snprintf(p1,256,"/Users/user/gravity/audio_investigation/stage_analysis/captures/%s/02_VirtBass.f32",trks[t]);
        snprintf(p2,256,"/Users/user/gravity/audio_investigation/stage_analysis/captures/%s/03_Tone1.f32",trks[t]);
        FILE *f1=fopen(p1,"rb"), *f2=fopen(p2,"rb");
        fseek(f1,0,SEEK_END); t1_nf[t]=ftell(f1)/8; rewind(f1);
        float *raw=malloc(t1_nf[t]*8); t1_in[t]=malloc(t1_nf[t]*8); t1_ref[t]=malloc(t1_nf[t]*8);
        fread(raw,4,t1_nf[t]*2,f1); fread(t1_ref[t],4,t1_nf[t]*2,f2); fclose(f1); fclose(f2);
        run_hp3(raw, t1_in[t], t1_nf[t], 48000.0);
        free(raw);
    }
    /* Load Tone2 Slot 3 */
    FILE *f3i=fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32","rb");
    FILE *f3r=fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s3_v100_ref.f32","rb");
    fseek(f3i,0,SEEK_END); size_t nf3=ftell(f3i)/8; rewind(f3i);
    float *x3i=malloc(nf3*8), *x3r=malloc(nf3*8);
    fread(x3i,4,nf3*2,f3i); fread(x3r,4,nf3*2,f3r); fclose(f3i); fclose(f3r);

    struct { const char *n; double Ql; int km; double W; } cfgs[] = {
        {"Q=.642 sp(.6/.3)", 0.642, 0, 0},
        {"Q=.651 sp(.6/.3)", 0.651, 0, 0},
        {"Q=.642 quad W=4 ", 0.642, 1, 4.0},
        {"Q=.651 quad W=4 ", 0.651, 1, 4.0},
        {"Q=.642 quad W=4.5",0.642, 1, 4.5},
        {"Q=.651 quad W=4.5",0.651, 1, 4.5},
        {"Q=.642 cub W=6.0", 0.642, 2, 6.0},
        {"Q=.651 cub W=6.0", 0.651, 2, 6.0},
        {"Q=.651 quad W=5.0",0.651, 1, 5.0},
    };
    printf("%-18s | sys_s  music  speech stepT  pink   | T2_S3\n", "Config");
    for(int c=0;c<9;c++){
        double v[5];
        for(int t=0;t<5;t++) v[t]=eval_ar1(t1_in[t],t1_ref[t],t1_nf[t], 574.7652587890625, 1.6, -6.0, 2.0, -25.748321533203125, 100.0, 200.0, cfgs[c].Ql, cfgs[c].km, cfgs[c].W, NULL);
        double v3 = eval_ar1(x3i, x3r, nf3, 120.13301849365234, 2.0, -6.0, 3.0, -22.9792537689209, 20.0, 100.0, cfgs[c].Ql, cfgs[c].km, cfgs[c].W, NULL);
        printf("%-18s | %5.2f  %5.2f  %5.2f  %5.2f  %5.2f  | %5.2f\n", cfgs[c].n, v[0],v[1],v[2],v[3],v[4], v3);
    }
    return 0;
}
