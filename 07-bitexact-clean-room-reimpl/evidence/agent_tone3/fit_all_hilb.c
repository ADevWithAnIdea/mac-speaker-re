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

typedef struct {
    const char *name;
    const char *ref_path;
    double f0, Q, g_db, R, T;
} Slot15;

static float *xin;
static double clp[5];

static double eval_s15(const float *xref, const double *sc, const double *bpL, const double *bpR,
                       size_t nf, const Slot15 *sl, const double p[4], int n_ap, int mode, int hop_ph, double *out_mx) {
    double fs = 48000.0;
    double slope = 1.0 - 1.0/sl->R, max_cut = fabs(sl->g_db), t_hi = sl->T + max_cut/slope;
    double ca[4]={0}, cb[4]={0};
    for (int k=0;k<n_ap;k++) {
        double fa = p[2*k], fb = p[2*k+1];
        if (mode == 0) {
            double ta = tan(M_PI*fa/fs), tb = tan(M_PI*fb/fs);
            ca[k] = (1-ta)/(1+ta); cb[k] = (1-tb)/(1+tb);
        } else {
            ca[k] = exp(-2*M_PI*fa/fs); cb[k] = exp(-2*M_PI*fb/fs);
        }
    }
    static float *gin = NULL, *gout = NULL;
    static size_t cap = 0;
    if (nf > cap) { gin = realloc(gin, nf*sizeof(float)); gout = realloc(gout, nf*sizeof(float)); cap = nf; }

    double xa[4]={0}, ya[4]={0}, xb[4]={0}, yb[4]={0}, env2 = 0.0;
    float cur_gt = 1.0f;
    for (size_t i = 0; i < nf; i++) {
        double va = sc[i], vb = sc[i];
        for (int s=0;s<n_ap;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
        for (int s=0;s<n_ap;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
        env2 = 0.5*(va*va + vb*vb);
        if ((int)(i & 15) == hop_ph) {
            double lv = 10.0*log10(env2 + 1e-30) - 3.010299956639812;
            double cl = slope * (sk(lv - sl->T, 4.0) - sk(lv - t_hi, 4.0));
            cur_gt = (float)pow(10.0, -cl / 20.0);
        }
        gin[i] = cur_gt;
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
    for (size_t pos = 0; pos < nf; pos += 512) {
        size_t m = (pos+512<=nf)?512:(nf-pos);
        const float *pi[1]={gin+pos}; float *po[1]={gout+pos};
        vDSP_biquadm(st, pi, 1, po, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(st);
    double sse=0, sig=0, mx=0;
    for (size_t i = 4096; i < nf; i++) {
        double g = gout[i];
        double oL = xin[2*i] + (g-1.0)*bpL[i], oR = xin[2*i+1] + (g-1.0)*bpR[i];
        double eL = oL - xref[2*i], eR = oR - xref[2*i+1];
        sse += eL*eL + eR*eR; sig += xref[2*i]*xref[2*i] + xref[2*i+1]*xref[2*i+1];
        if (fabs(eL)>mx) mx=fabs(eL); if (fabs(eR)>mx) mx=fabs(eR);
    }
    if (out_mx) *out_mx = mx;
    return 10.0 * log10(sig / sse);
}

/* Also test 2x-decimated baseline */
static double eval_s15_old(const float *xref, const double *sc, const double *bpL, const double *bpR,
                           size_t nf, const Slot15 *sl, double *out_mx) {
    double fs = 48000.0, fs_h = 24000.0;
    double slope = 1.0 - 1.0/sl->R, max_cut = fabs(sl->g_db), t_hi = sl->T + max_cut/slope;
    double ca[2], cb[2];
    double f_lo = 95.7, f_hi = 10000.0, r = pow(f_hi/f_lo, 1.0/3.0);
    for (int k=0;k<2;k++) {
        double ta = tan(M_PI*f_lo*pow(r,2*k)/fs_h), tb = tan(M_PI*f_lo*pow(r,2*k+1)/fs_h);
        ca[k]=(1-ta)/(1+ta); cb[k]=(1-tb)/(1+tb);
    }
    float *gin = malloc(nf*sizeof(float)), *gout = malloc(nf*sizeof(float));
    double xa[2]={0}, ya[2]={0}, xb[2]={0}, yb[2]={0}, env2 = 0.0;
    float cur_gt = 1.0f;
    for (size_t i = 0; i < nf; i++) {
        if (i & 1) {
            double va = sc[i], vb = sc[i];
            for (int s=0;s<2;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
            for (int s=0;s<2;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
            env2 = 0.5*(va*va + vb*vb);
        }
        if ((i & 15) == 0) {
            double lv = 10.0*log10(env2 + 1e-30) - 3.010299956639812;
            double cl = slope * (sk(lv - sl->T, 4.0) - sk(lv - t_hi, 4.0));
            cur_gt = (float)pow(10.0, -cl / 20.0);
        }
        gin[i] = cur_gt;
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
    for (size_t pos = 0; pos < nf; pos += 512) {
        size_t m = (pos+512<=nf)?512:(nf-pos);
        const float *pi[1]={gin+pos}; float *po[1]={gout+pos};
        vDSP_biquadm(st, pi, 1, po, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(st);
    double sse=0, sig=0, mx=0;
    for (size_t i = 4096; i < nf; i++) {
        double g = gout[i];
        double oL = xin[2*i] + (g-1.0)*bpL[i], oR = xin[2*i+1] + (g-1.0)*bpR[i];
        double eL = oL - xref[2*i], eR = oR - xref[2*i+1];
        sse += eL*eL + eR*eR; sig += xref[2*i]*xref[2*i] + xref[2*i+1]*xref[2*i+1];
        if (fabs(eL)>mx) mx=fabs(eL); if (fabs(eR)>mx) mx=fabs(eR);
    }
    free(gin); free(gout);
    if (out_mx) *out_mx = mx;
    return 10.0 * log10(sig / sse);
}

int main(void) {
    FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32", "rb");
    fseek(fi, 0, SEEK_END); size_t nf = ftell(fi) / 8; rewind(fi);
    xin = malloc(nf * 8);
    fread(xin, 4, nf * 2, fi);
    fclose(fi);

    double fs = 48000.0;
    double Kl = tan(M_PI*20.0/fs), dl = 1 + Kl/0.651 + Kl*Kl;
    clp[0]=(float)(Kl*Kl/dl); clp[1]=(float)(2*Kl*Kl/dl); clp[2]=clp[0]; clp[3]=(float)(2*(Kl*Kl-1)/dl); clp[4]=(float)((1-Kl/0.651+Kl*Kl)/dl);

    Slot15 slots[4] = {
        {"Slot 10 (f0=206.5)", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s10_ref.f32",      206.54730224609375, 3.0, -2.558959722518921, 2.5, -27.77104377746582},
        {"Slot 13 (f0=610.6)", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s13_v100_ref.f32", 610.5720825195312,  2.0, -2.0,               2.0, -20.0},
        {"Slot  2 (f0=948.4)", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s2_v100_ref.f32",  948.3499755859375,  2.0, -2.5885653495788574,2.0, -17.07217788696289},
        {"Slot  0 (f0=1910 )", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s0_v100_ref.f32",  1910.005615234375,  1.6, -2.0,               2.0, -23.678184509277344},
    };

    float *xref = malloc(nf * 8);
    double *bpL = malloc(nf * sizeof(double)), *bpR = malloc(nf * sizeof(double)), *sc = malloc(nf * sizeof(double));

    for (int idx = 0; idx < 4; idx++) {
        Slot15 *sl = &slots[idx];
        FILE *fr = fopen(sl->ref_path, "rb");
        fread(xref, 4, nf * 2, fr);
        fclose(fr);

        double K = tan(M_PI*sl->f0/fs), d = 1 + K/sl->Q + K*K;
        double b0=(K/sl->Q)/d, b2=-b0, a1=2*(K*K-1)/d, a2=(1-K/sl->Q+K*K)/d;
        double z1L=0,z2L=0,z1R=0,z2R=0,z1S=0,z2S=0;
        for (size_t i=0;i<nf;i++){
            double xL=xin[2*i], xR=xin[2*i+1];
            double yL=b0*xL+z1L; z1L=-a1*yL+z2L; z2L=b2*xL-a2*yL; bpL[i]=yL;
            double yR=b0*xR+z1R; z1R=-a1*yR+z2R; z2R=b2*xR-a2*yR; bpR[i]=yR;
            double xs=xL+xR; double yS=b0*xs+z1S; z1S=-a1*yS+z2S; z2S=b2*xs-a2*yS; sc[i]=yS;
        }
        double mx_old;
        double s_old = eval_s15_old(xref, sc, bpL, bpR, nf, sl, &mx_old);

        /* Optimize 4 poles (2+2) on first 200k */
        double p[4] = {0.12*sl->f0, 0.50*sl->f0, 1.80*sl->f0, 6.00*sl->f0};
        for (int k=0;k<4;k++) if (p[k] > 21000.0) p[k] = 21000.0;
        double cur = eval_s15(xref, sc, bpL, bpR, 200000, sl, p, 2, 0, 0, NULL);
        double step = 0.30;
        for (int it = 0; it < 60; it++) {
            int imp = 0;
            for (int k = 0; k < 4; k++) {
                double o = p[k];
                for (int s = -1; s <= 1; s += 2) {
                    p[k] = o * exp(s * step);
                    if (p[k] < 1.0 || p[k] > 23500.0) { p[k] = o; continue; }
                    double v = eval_s15(xref, sc, bpL, bpR, 200000, sl, p, 2, 0, 0, NULL);
                    if (v > cur) { cur = v; o = p[k]; imp = 1; } else p[k] = o;
                }
            }
            if (!imp) step *= 0.5;
            if (step < 2e-3) break;
        }
        double mx_new;
        double s_new = eval_s15(xref, sc, bpL, bpR, nf, sl, p, 2, 0, 0, &mx_new);
        printf("%s: OLD=%.2f (%.3e) -> NEW=%.2f (%.3e) | p=[%.1f, %.1f, %.1f, %.1f] | p/f0=[%.3f, %.3f, %.3f, %.3f]\n",
               sl->name, s_old, mx_old, s_new, mx_new, p[0], p[1], p[2], p[3],
               p[0]/sl->f0, p[1]/sl->f0, p[2]/sl->f0, p[3]/sl->f0);

        /* Also test 1+1 allpass (2 poles)! */
        double p2[4] = {0.3*sl->f0, 3.0*sl->f0, 0, 0};
        if (p2[1] > 21000.0) p2[1] = 21000.0;
        cur = eval_s15(xref, sc, bpL, bpR, 200000, sl, p2, 1, 0, 0, NULL);
        step = 0.30;
        for (int it = 0; it < 50; it++) {
            int imp = 0;
            for (int k = 0; k < 2; k++) {
                double o = p2[k];
                for (int s = -1; s <= 1; s += 2) {
                    p2[k] = o * exp(s * step);
                    if (p2[k] < 1.0 || p2[k] > 23500.0) { p2[k] = o; continue; }
                    double v = eval_s15(xref, sc, bpL, bpR, 200000, sl, p2, 1, 0, 0, NULL);
                    if (v > cur) { cur = v; o = p2[k]; imp = 1; } else p2[k] = o;
                }
            }
            if (!imp) step *= 0.5;
            if (step < 2e-3) break;
        }
        double mx1;
        double s1 = eval_s15(xref, sc, bpL, bpR, nf, sl, p2, 1, 0, 0, &mx1);
        printf("   1+1 allpass: SNR=%.2f (%.3e) | p=[%.1f, %.1f] | p/f0=[%.3f, %.3f] | p0*p1/f0^2=%.3f\n",
               s1, mx1, p2[0], p2[1], p2[0]/sl->f0, p2[1]/sl->f0, (p2[0]*p2[1])/(sl->f0*sl->f0));
    }
    return 0;
}
