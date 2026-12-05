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

static double eval_c(const float *xref, const double *sc, const double *bpL, const double *bpR,
                     size_t nf, const Slot15 *sl, const double *cA, int nA, const double *cB, int nB,
                     int decim, int hop_ph, double *out_mx) {
    double slope = 1.0 - 1.0/sl->R, max_cut = fabs(sl->g_db), t_hi = sl->T + max_cut/slope;
    static float *gin = NULL, *gout = NULL;
    static size_t cap = 0;
    if (nf > cap) { gin = realloc(gin, nf*sizeof(float)); gout = realloc(gout, nf*sizeof(float)); cap = nf; }

    double xa[4]={0}, ya[4]={0}, xb[4]={0}, yb[4]={0}, env2 = 0.0;
    float cur_gt = 1.0f;
    for (size_t i = 0; i < nf; i++) {
        if (!decim || (i & 1)) {
            double va = sc[i], vb = sc[i];
            for (int s=0;s<nA;s++){double y=xa[s]+cA[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
            for (int s=0;s<nB;s++){double y=xb[s]+cB[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
            env2 = 0.5*(va*va + vb*vb);
        }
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
    size_t worst_i = 0;
    for (size_t i = 4096; i < nf; i++) {
        double g = gout[i];
        double oL = xin[2*i] + (g-1.0)*bpL[i], oR = xin[2*i+1] + (g-1.0)*bpR[i];
        double eL = oL - xref[2*i], eR = oR - xref[2*i+1];
        sse += eL*eL + eR*eR; sig += xref[2*i]*xref[2*i] + xref[2*i+1]*xref[2*i+1];
        if (fabs(eL)>mx){mx=fabs(eL);worst_i=i;} if (fabs(eR)>mx){mx=fabs(eR);worst_i=i;}
    }
    if (out_mx) *out_mx = mx;
    return 10.0 * log10(sig / sse);
}

int main(void) {
    FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32", "rb");
    fseek(fi, 0, SEEK_END); size_t nf = ftell(fi) / 8; rewind(fi);
    xin = malloc(nf * 8); fread(xin, 4, nf * 2, fi); fclose(fi);

    double fs = 48000.0;
    double Kl = tan(M_PI*20.0/fs), dl = 1 + Kl/0.651 + Kl*Kl;
    clp[0]=(float)(Kl*Kl/dl); clp[1]=(float)(2*Kl*Kl/dl); clp[2]=clp[0]; clp[3]=(float)(2*(Kl*Kl-1)/dl); clp[4]=(float)((1-Kl/0.651+Kl*Kl)/dl);

    Slot15 slots[4] = {
        {"Slot 10 ( 206.5)", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s10_ref.f32",      206.54730224609375, 3.0, -2.558959722518921, 2.5, -27.77104377746582},
        {"Slot 13 ( 610.6)", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s13_v100_ref.f32", 610.5720825195312,  2.0, -2.0,               2.0, -20.0},
        {"Slot  2 ( 948.4)", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s2_v100_ref.f32",  948.3499755859375,  2.0, -2.5885653495788574,2.0, -17.07217788696289},
        {"Slot  0 (1910.0)", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s0_v100_ref.f32",  1910.005615234375,  1.6, -2.0,               2.0, -23.678184509277344},
    };
    float *xref = malloc(nf * 8);
    double *bpL = malloc(nf * sizeof(double)), *bpR = malloc(nf * sizeof(double)), *sc = malloc(nf * sizeof(double));

    for (int idx = 0; idx < 4; idx++) {
        Slot15 *sl = &slots[idx];
        FILE *fr = fopen(sl->ref_path, "rb"); fread(xref, 4, nf * 2, fr); fclose(fr);
        double K = tan(M_PI*sl->f0/fs), d = 1 + K/sl->Q + K*K;
        double b0=(K/sl->Q)/d, b2=-b0, a1=2*(K*K-1)/d, a2=(1-K/sl->Q+K*K)/d;
        double z1L=0,z2L=0,z1R=0,z2R=0,z1S=0,z2S=0;
        for (size_t i=0;i<nf;i++){
            double xL=xin[2*i], xR=xin[2*i+1];
            double yL=b0*xL+z1L; z1L=-a1*yL+z2L; z2L=b2*xL-a2*yL; bpL[i]=yL;
            double yR=b0*xR+z1R; z1R=-a1*yR+z2R; z2R=b2*xR-a2*yR; bpR[i]=yR;
            double xs=xL+xR; double yS=b0*xs+z1S; z1S=-a1*yS+z2S; z2S=b2*xs-a2*yS; sc[i]=yS;
        }
        /* Check how much oracle differs from passthrough (bypass) */
        double sse0=0, sig0=0;
        for(size_t i=4096;i<nf;i++){double eL=xin[2*i]-xref[2*i], eR=xin[2*i+1]-xref[2*i+1]; sse0+=eL*eL+eR*eR; sig0+=xref[2*i]*xref[2*i]+xref[2*i+1]*xref[2*i+1];}

        /* 1. Old 2x-decim fixed 95.7..10k */
        double ca_o[2], cb_o[2], r_o = pow(10000.0/95.7, 1.0/3.0);
        for(int k=0;k<2;k++){double ta=tan(M_PI*95.7*pow(r_o,2*k)/24000.0), tb=tan(M_PI*95.7*pow(r_o,2*k+1)/24000.0); ca_o[k]=(1-ta)/(1+ta); cb_o[k]=(1-tb)/(1+tb);}
        double mx;
        double s_old = eval_c(xref, sc, bpL, bpR, nf, sl, ca_o, 2, cb_o, 2, 1, 0, &mx);

        /* 2. 48k 2+2 with rK0 = [0.061, 0.408, 1.460, 6.481] * K0 */
        double r4[4] = {0.06134, 0.40754, 1.45999, 6.48142};
        double ca4[2], cb4[2];
        for(int k=0;k<2;k++){double ta=r4[2*k]*K, tb=r4[2*k+1]*K; ca4[k]=(1-ta)/(1+ta); cb4[k]=(1-tb)/(1+tb);}
        double s_4 = eval_c(xref, sc, bpL, bpR, nf, sl, ca4, 2, cb4, 2, 0, 0, &mx);

        /* 3. 48k 1+2 with rK0 = [0.37944, 1.52874, 6.54458] * K0 */
        double r3[3] = {0.37944, 1.52874, 6.54458};
        double ca3[1] = {(1 - r3[1]*K)/(1 + r3[1]*K)};
        double cb3[2] = {(1 - r3[0]*K)/(1 + r3[0]*K), (1 - r3[2]*K)/(1 + r3[2]*K)};
        double s_3 = eval_c(xref, sc, bpL, bpR, nf, sl, ca3, 1, cb3, 2, 0, 0, &mx);

        /* 4. 48k 2+2 with rK0 = [0.11, 0.516, 1.604, 6.130] * K0 */
        double r4b[4] = {0.1095, 0.5162, 1.6041, 6.1303};
        double ca4b[2], cb4b[2];
        for(int k=0;k<2;k++){double ta=r4b[2*k]*K, tb=r4b[2*k+1]*K; ca4b[k]=(1-ta)/(1+ta); cb4b[k]=(1-tb)/(1+tb);}
        double s_4b = eval_c(xref, sc, bpL, bpR, nf, sl, ca4b, 2, cb4b, 2, 0, 0, &mx);

        printf("%s (bypass=%.2f): OLD=%.2f | 2+2(r4)=%.2f | 1+2(r3)=%.2f | 2+2(r4b)=%.2f (max=%.3e)\n",
               sl->name, 10*log10(sig0/sse0), s_old, s_4, s_3, s_4b, mx);
    }
    return 0;
}
