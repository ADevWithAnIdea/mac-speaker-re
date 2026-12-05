#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* Test f0-scaled Hilbert architectures DIRECTLY on real audio tone2_s10_ref.f32 (Slot 10 solo, f0=1796.05 Hz, Q=1.352, g=-5.8 dB, R=3.5, T=-30.43 dB)! */
/* Wait: first verify exact Slot 10 params from Tone2! Let's read them or pass via argv! */
static double sk(double u, double W) {
    if (u <= -0.5*W) return 0.0;
    if (u >=  0.5*W) return u;
    double t = u + 0.5*W;
    return (t*t)/(2.0*W);
}

int main(int argc, char **argv) {
    /* Load 04_XTC.f32 (input to Tone2) and tone2_s10_ref.f32! */
    const char *in_path = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/04_XTC.f32";
    const char *ref_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s10_ref.f32";
    FILE *fi = fopen(in_path, "rb"), *fr = fopen(ref_path, "rb");
    if (!fi || !fr) { printf("open err\n"); return 1; }
    fseek(fr, 0, SEEK_END); size_t sz = ftell(fr); rewind(fr);
    size_t n_f = sz / 8; /* stereo float32 */
    if (n_f > 200000) n_f = 200000;
    float *xin = malloc(n_f * 8), *xref = malloc(n_f * 8);
    fread(xin, 4, n_f * 2, fi); fread(xref, 4, n_f * 2, fr);
    fclose(fi); fclose(fr);
    printf("Loaded %zu frames of Slot 10 solo ref\n", n_f);

    /* Slot 10 params (passed on cmdline or hardcoded from Tone2 introspect) */
    double f0 = atof(argv[1]), Q = atof(argv[2]), g_db = atof(argv[3]), R = atof(argv[4]), T = atof(argv[5]);
    double fs = 48000.0;
    double K = tan(M_PI * f0 / fs), d = 1 + K/Q + K*K;
    double b0 = (K/Q)/d, b2 = -b0, a1 = 2*(K*K-1)/d, a2 = (1-K/Q+K*K)/d;

    /* Precompute bpL, bpR, sc */
    double *bpL = malloc(n_f*sizeof(double)), *bpR = malloc(n_f*sizeof(double)), *sc = malloc(n_f*sizeof(double));
    double z1L=0,z2L=0,z1R=0,z2R=0,z1S=0,z2S=0;
    for (size_t i = 0; i < n_f; i++) {
        double xL = xin[2*i], xR = xin[2*i+1];
        double yL = b0*xL + z1L; z1L = -a1*yL + z2L; z2L = b2*xL - a2*yL; bpL[i] = yL;
        double yR = b0*xR + z1R; z1R = -a1*yR + z2R; z2R = b2*xR - a2*yR; bpR[i] = yR;
        double xs = xL + xR;
        double yS = b0*xs + z1S; z1S = -a1*yS + z2S; z2S = b2*xs - a2*yS; sc[i] = yS;
    }

    /* Setup vDSP_biquadm lp_g (20 Hz, Q=0.651, f32 c) */
    double Kl = tan(M_PI*20.0/fs), dl = 1 + Kl/0.651 + Kl*Kl;
    double clp[5] = {(float)(Kl*Kl/dl), (float)(2*Kl*Kl/dl), (float)(Kl*Kl/dl), (float)(2*(Kl*Kl-1)/dl), (float)((1-Kl/0.651+Kl*Kl)/dl)};

    /* Evaluate a Hilbert config (na, nb, ra[], rb[], delay_b, decim2, hop_phase, mode) on steady [4096..n_f] */
    float *gin = malloc(n_f*sizeof(float)), *gout = malloc(n_f*sizeof(float));
    double slope = 1.0 - 1.0/R, max_cut = fabs(g_db), t_hi = T + max_cut/slope;

    typedef struct { const char *name; int na, nb, db, decim, mode; double ra[4], rb[4]; } HCfg;
    HCfg cfgs[] = {
        {"Current 2x-decim fixed 95.7..10k", 2, 2, 0, 1, 0, {95.7/f0, 2121.0/f0}, {450.5/f0, 10000.0/f0}},
        {"Full48k (2+1) m=0 [0.437,7.17 / 1.88]", 2, 1, 0, 0, 0, {0.4371, 7.1673}, {1.8804}},
        {"Full48k (2+1) m=2 [0.498,6.56 / 1.57]", 2, 1, 0, 0, 2, {0.4976, 6.5649}, {1.5706}},
        {"Full48k (2+2) m=0 [0.215,1.72 / 0.515,7.13]", 2, 2, 0, 0, 0, {0.2147, 1.7231}, {0.5153, 7.1297}},
        {"Full48k (2+2) m=2 [0.075,0.929 / 0.218,5.82]", 2, 2, 0, 0, 2, {0.0750, 0.9286}, {0.2178, 5.8184}},
        {"Full48k (2+2 d=1) m=0 [0.052,0.889 / 0.204,8.46]", 2, 2, 1, 0, 0, {0.0523, 0.8886}, {0.2039, 8.4567}},
        {"Full48k (3+3 d=1) m=0 [0.061,0.824,38 / 0.206,7.34,57]", 3, 3, 1, 0, 0, {0.0614, 0.8238, 38.4}, {0.2056, 7.3379, 56.9}},
        {"Full48k (1+1) m=0 [0.414, 2.414]*f0", 1, 1, 0, 0, 0, {0.4142}, {2.4142}},
        {"Full48k (1+1) m=0 [0.616, 4.678]*f0", 1, 1, 0, 0, 0, {0.6158}, {4.6784}},
        {"Full48k (2+2) geom 0.15*f0..12*f0", 2, 2, 0, 0, 0, {0.15, 1.34}, {0.45, 4.0}},
        {"Full48k (2+2) geom 0.15*f0..20*f0", 2, 2, 0, 0, 0, {0.15, 3.91}, {0.766, 20.0}},
    };
    int nc = sizeof(cfgs)/sizeof(cfgs[0]);
    for (int ci = 0; ci < nc; ci++) {
        HCfg *c = &cfgs[ci];
        double f_use = c->decim ? 0.5*fs : fs;
        double ca[4], cb[4];
        for (int k=0;k<c->na;k++){
            double fp = c->ra[k]*f0;
            if (c->mode==0){ if(fp>0.495*f_use) fp=0.495*f_use; double t=tan(M_PI*fp/f_use); ca[k]=(1-t)/(1+t); }
            else ca[k]=exp(-2*M_PI*fp/f_use);
        }
        for (int k=0;k<c->nb;k++){
            double fp = c->rb[k]*f0;
            if (c->mode==0){ if(fp>0.495*f_use) fp=0.495*f_use; double t=tan(M_PI*fp/f_use); cb[k]=(1-t)/(1+t); }
            else cb[k]=exp(-2*M_PI*fp/f_use);
        }
        double xa[4]={0},ya[4]={0},xb[4]={0},yb[4]={0}, qprev=0, env2=0;
        float cur_gt = 1.0f;
        for (size_t i = 0; i < n_f; i++) {
            if (!c->decim || (i & 1)) {
                double va = sc[i], vb = sc[i];
                for (int s=0;s<c->na;s++){ double y=xa[s]+ca[s]*(ya[s]-va); xa[s]=va; ya[s]=y; va=y; }
                for (int s=0;s<c->nb;s++){ double y=xb[s]+cb[s]*(yb[s]-vb); xb[s]=vb; yb[s]=y; vb=y; }
                double qv = c->db ? qprev : vb;
                qprev = vb;
                env2 = 0.5*(va*va + qv*qv);
            }
            if ((i & 15) == 0) {
                double lv = 10.0*log10(env2 + 1e-30) - 3.010299956639812;
                double cl = slope * (sk(lv - T, 4.0) - sk(lv - t_hi, 4.0));
                cur_gt = (float)pow(10.0, -cl / 20.0);
            }
            gin[i] = cur_gt;
        }
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
        float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
        const float *ins[1]={w1}; float *outs[1]={w2};
        for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
        for (size_t pos = 0; pos < n_f; pos += 512) {
            size_t m = (pos+512<=n_f)?512:(n_f-pos);
            const float *pi[1] = {gin+pos}; float *po[1] = {gout+pos};
            vDSP_biquadm(st, pi, 1, po, 1, (vDSP_Length)m);
        }
        vDSP_biquadm_DestroySetup(st);
        double sse=0, sig=0, mx=0;
        for (size_t i = 4096; i < n_f; i++) {
            double g = gout[i];
            double oL = xin[2*i]   + (g-1.0)*bpL[i];
            double oR = xin[2*i+1] + (g-1.0)*bpR[i];
            double eL = oL - xref[2*i], eR = oR - xref[2*i+1];
            sse += eL*eL + eR*eR;
            sig += xref[2*i]*xref[2*i] + xref[2*i+1]*xref[2*i+1];
            if (fabs(eL)>mx) mx=fabs(eL); if (fabs(eR)>mx) mx=fabs(eR);
        }
        printf("%-55s: SNR=%6.2f dB  max=%.4e\n", c->name, 10*log10(sig/sse), mx);
    }
    return 0;
}
