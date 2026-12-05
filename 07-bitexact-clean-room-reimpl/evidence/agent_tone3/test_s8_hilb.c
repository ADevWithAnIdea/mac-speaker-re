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

int main(void) {
    const char *in_path = "/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32";
    const char *ref_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v025_ref.f32";
    FILE *fi = fopen(in_path, "rb"), *fr = fopen(ref_path, "rb");
    if (!fi || !fr) { printf("open err\n"); return 1; }
    fseek(fr, 0, SEEK_END); size_t sz = ftell(fr); rewind(fr);
    size_t n_f = sz / 8;
    float *xin = malloc(n_f * 8), *xref = malloc(n_f * 8);
    fread(xin, 4, n_f * 2, fi); fread(xref, 4, n_f * 2, fr);
    fclose(fi); fclose(fr);
    printf("Loaded %zu frames of Slot 8 v025 solo ref\n", n_f);

    /* Exact Aux-0 morphed Slot 8 params at mvsc=0.25:
     * pt_m = 0.44221925735473633, u = 0.25 / pt_m
     * f0 = 400 + u*(374.1657409667969 - 400) = 385.395119694...
     * g_db = 18 + u*(8 - 18) = 12.34671419...
     * ratio = 2.5, thresh = -14.695173263549805
     */
    double pt_m = 0.44221925735473633, u = 0.25 / pt_m;
    double f0 = 400.0 + u * (374.1657409667969 - 400.0);
    double g_db = 18.0 + u * (8.0 - 18.0);
    double ratio = 2.5, thresh = -14.695173263549805, fs = 48000.0;
    double slope = 1.0 - 1.0/ratio, t_lo = thresh - g_db/slope;
    double G_max = pow(10.0, g_db/20.0);

    /* Precompute sc = LP2(f0, 0.7071)(L + R) */
    double Ksc = tan(M_PI*f0/fs), dsc = 1.0 + Ksc/0.7071067811865476 + Ksc*Ksc;
    double sb0 = Ksc*Ksc/dsc, sb1 = 2*sb0, sb2 = sb0, sa1 = 2*(Ksc*Ksc-1)/dsc, sa2 = (1-Ksc/0.7071067811865476+Ksc*Ksc)/dsc;
    double *sc = malloc(n_f * sizeof(double));
    double sz1=0, sz2=0;
    for (size_t i = 0; i < n_f; i++) {
        double xs = (double)xin[2*i] + (double)xin[2*i+1];
        double y = sb0*xs + sz1; sz1 = sb1*xs - sa1*y + sz2; sz2 = sb2*xs - sa2*y;
        sc[i] = y;
    }

    double Kl = tan(M_PI*20.0/fs), dl = 1 + Kl/0.651 + Kl*Kl;
    double clp[5] = {(float)(Kl*Kl/dl), (float)(2*Kl*Kl/dl), (float)(Kl*Kl/dl), (float)(2*(Kl*Kl-1)/dl), (float)((1-Kl/0.651+Kl*Kl)/dl)};
    float *gin = malloc(n_f*sizeof(float)), *gout = malloc(n_f*sizeof(float));

    double f_los[] = {95.7, 40.0, 20.0, 14.0, 10.5, 8.0, 5.0};
    double f_his[] = {10000.0, 4000.0, 2000.0, 1000.0};
    for (int decim = 1; decim >= 0; decim--) {
        for (int fi = 0; fi < 7; fi++) {
            for (int hi = 0; hi < 4; hi++) {
                double f_lo = f_los[fi], f_hi = f_his[hi];
                if (decim == 1 && hi > 0 && fi > 0) continue;
                double f_use = decim ? 0.5*fs : fs;
                double r = pow(f_hi / f_lo, 1.0 / 3.0);
                double ca[2], cb[2];
                for (int k = 0; k < 2; k++) {
                    double ta = tan(M_PI * (f_lo * pow(r, 2*k)) / f_use);
                    double tb = tan(M_PI * (f_lo * pow(r, 2*k+1)) / f_use);
                    ca[k] = (1-ta)/(1+ta); cb[k] = (1-tb)/(1+tb);
                }
                double xa[2]={0},ya[2]={0},xb[2]={0},yb[2]={0}, env2=0;
                float cur_gt = (float)G_max;
                for (size_t i = 0; i < n_f; i++) {
                    if (!decim || (i & 1)) {
                        double va = sc[i], vb = sc[i];
                        for (int s=0;s<2;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
                        for (int s=0;s<2;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
                        env2 = 0.5*(va*va + vb*vb);
                    }
                    if ((i & 15) == 0) {
                        double lv = 10.0*log10(env2 + 1e-30) - 3.010299956639812;
                        double cl = slope * (sk(thresh - lv, 4.0) - sk(t_lo - lv, 4.0));
                        cur_gt = (float)pow(10.0, cl / 20.0);
                    }
                    gin[i] = cur_gt;
                }
                vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
                float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
                const float *ins[1]={w1}; float *outs[1]={w2};
                for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
                for (size_t pos = 0; pos < n_f; pos += 512) {
                    size_t m = (pos+512<=n_f)?512:(n_f-pos);
                    const float *pi[1]={gin+pos}; float *po[1]={gout+pos};
                    vDSP_biquadm(st, pi, 1, po, 1, (vDSP_Length)m);
                }
                vDSP_biquadm_DestroySetup(st);

                /* Run exact LP1 + 1024-boxcar + 961-xfade */
                double K = 2.0 * M_PI * f0 / fs;
                double kp_old = K/G_max, kp_new = K/G_max, zLo=0, zRo=0, zLn=0, zRn=0;
                double g_ring[1024], g_sum=0; size_t g_idx=0, g_cnt=0;
                int xf_len = 961, xf_pos = 961; double inv_xf = 1.0/960.0;
                double sse=0, sig=0, mx=0;
                for (size_t pos = 0; pos < n_f; pos += 512) {
                    size_t m = (pos+512<=n_f)?512:(n_f-pos);
                    for (size_t k=0;k<m;k++){
                        double gv = gout[pos+k]; if (gv<0.2) gv=0.2;
                        if (g_cnt<1024){g_ring[g_idx]=gv; g_sum+=gv; g_cnt++;}
                        else {g_sum+=gv-g_ring[g_idx]; g_ring[g_idx]=gv;}
                        g_idx=(g_idx+1)&1023;
                    }
                    if (xf_pos >= xf_len) {
                        kp_new = K / (g_sum / (double)g_cnt);
                        if (pos == 0) kp_old = kp_new;
                        zLn = zLo; zRn = zRo; xf_pos = 0;
                    }
                    double pb0o=kp_old/(1+kp_old), pa1o=(kp_old-1)/(1+kp_old);
                    double pb0n=kp_new/(1+kp_new), pa1n=(kp_new-1)/(1+kp_new);
                    for (size_t k=0;k<m;k++){
                        size_t i = pos + k;
                        double xL = xin[2*i], xR = xin[2*i+1], G = gout[i];
                        double lo = pb0o*xL + zLo; zLo = pb0o*xL - pa1o*lo;
                        double ro = pb0o*xR + zRo; zRo = pb0o*xR - pa1o*ro;
                        double lL = lo, lR = ro;
                        if (xf_pos < xf_len) {
                            double ln = pb0n*xL + zLn; zLn = pb0n*xL - pa1n*ln;
                            double rn = pb0n*xR + zRn; zRn = pb0n*xR - pa1n*rn;
                            double uu = xf_pos * inv_xf, ww = uu*uu;
                            lL = lo + ww*(ln - lo); lR = ro + ww*(rn - ro);
                            xf_pos++;
                            if (xf_pos == xf_len) { kp_old=kp_new; zLo=zLn; zRo=zRn; }
                        }
                        double oL = xL + (G-1.0)*lL, oR = xR + (G-1.0)*lR;
                        if (i >= 4096) {
                            double eL = oL - xref[2*i], eR = oR - xref[2*i+1];
                            sse += eL*eL + eR*eR; sig += xref[2*i]*xref[2*i] + xref[2*i+1]*xref[2*i+1];
                            if (fabs(eL)>mx) mx=fabs(eL); if (fabs(eR)>mx) mx=fabs(eR);
                        }
                    }
                }
                double snr = 10.0*log10(sig/sse);
                if (snr > 46.5 || (fi==0 && hi==0)) {
                    printf("decim=%d f_lo=%5.1f f_hi=%6.0f: SNR=%6.2f dB  max=%.4e\n", decim, f_lo, f_hi, snr, mx);
                }
            }
        }
    }
    return 0;
}
