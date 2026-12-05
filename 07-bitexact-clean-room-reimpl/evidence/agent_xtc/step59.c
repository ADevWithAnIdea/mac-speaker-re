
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

static void conv1536_sh256(const float *h1023, float *out512) {
    int Ndft = 1536, N2 = 768;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, Ndft, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, Ndft, vDSP_DFT_INVERSE);
    float *tmp = a64(Ndft), *out = a64(Ndft);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / (float)(4 * Ndft);
    memcpy(tmp + 512, h1023, 1023 * 4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    memset(tmp, 0, Ndft * 4); tmp[1024 + 256] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    memcpy(out512, out, 512 * 4);
    free(tmp); free(out); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}

void crack_xover_noopt(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                       const float *refBL, const float *refBR) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], out512[512];

    /* Test Xover M[k] variants on Stage B noopt (L and R)!
     * Wait: Remember Butterworth squared magnitude is 1/(1+(f/fc)^(2*order)) or 1/(1+(f/fc)^order)!
     * What about:
     *   0: f64 M_hp * M_lp, nyq = sgn * |E[511]|
     *   1: f32 M_hp * M_lp (powf), nyq = sgn * |E[511]|
     *   2: f32 M_hp * M_lp, nyq = sgn * M[511] * |W[511]| (for L: M[511]*(-|W11[511]|) + (1-M[511])*1.0?!)
     *   3: f64 M_hp * M_lp, nyq = M[511]*(-|W11[511]|) + (1-M[511])*1.0 (L) / M[511]*|W12[511]| (R)
     *   4: f64 M_hp * M_lp with f_nyq = 24000 Hz! nyq = M(24k)*(-|W11[511]|) + (1-M(24k))
     *   5: f32 M_hp * M_lp with f = k * (48000.0f / 1024.0f), f_nyq = 24000.0f
     *   6: f32 (float)M_hp_f64 * (float)M_lp_f64, then f32 M*(W-1)+1
     *   7: f32 M = (1 - 1/(1+(f/hp)^4)) * (1/(1+(f/lp)^4)) [Wait: 1 - LP(hp) = (f/hp)^4 / (1+(f/hp)^4)!!]
     *   8: f64 M = ((f/hp)^4 / (1+(f/hp)^4)) * (1/(1+(f/lp)^4))
     *   9: f32 M = 1/(1+(hp/f)^4) * 1/(1+(f/lp)^4) computed via 1 / ((1+(hp/f)^4)*(1+(f/lp)^4))
     *  10: f64 M computed via 1 / ((1+(hp/f)^4)*(1+(f/lp)^4))
     *  11: f32 M_hp = 1/(1+powf(hp/f, 4)), M_lp = 1/(1+powf(f/lp, 4)), W_eff = M_lp*(M_hp*(W-1)+1) (sequential!)
     *  12: f64 sequential HP then LP!
     *  13: f64 M(k) with df = 48000.0/1024.0, nyq = -|E[511]| for L, +|E[511]| for R
     */
    const char *names[] = {
        "0: f64 M_hp*M_lp, nyq=sgn*|E511|",
        "1: f32 powf M_hp*M_lp, nyq=sgn*|E511|",
        "2: f32 M_hp*M_lp, nyq=M511*Wnyq + (1-M511)",
        "3: f64 M_hp*M_lp, nyq=M511*Wnyq + (1-M511)",
        "4: f64 M(24k) nyq=M(24k)*Wnyq + (1-M(24k))",
        "5: f32 M(24k) nyq=M(24k)*Wnyq + (1-M(24k))",
        "6: f32 (f64 M) -> f32 M*(W-1)+1, nyq=sgn*|E511|",
        "7: f32 (f/hp)^4/(1+(f/hp)^4) * 1/(1+(f/lp)^4)",
        "8: f64 (f/hp)^4/(1+(f/hp)^4) * 1/(1+(f/lp)^4)",
        "9: f32 1/((1+(hp/f)^4)*(1+(f/lp)^4))",
        "10: f64 1/((1+(hp/f)^4)*(1+(f/lp)^4))",
        "11: f32 sequential HP then LP",
        "12: f64 sequential HP then LP",
        "13: f64 M_hp*M_lp, nyq = -|E511| (L) / +|E511| (R)",
        "14: f64 M_hp*M_lp, nyq = E511.r",
        "15: f32 M_hp*M_lp, nyq = (1-M511)*1 + M511*(+|W511|)",
    };

    for (int ch = 0; ch < 2; ch++) {
        printf("\n=== Stage B noopt %s (Conv1536) ===\n", ch ? "R (W12)" : "L (W11)");
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? refBR : refBL;
        float w_nyq = (ch ? +1.0f : -1.0f) * hypotf(Wr[511], Wi[511]);

        for (int m = 0; m < 16; m++) {
            r512[0] = ch ? 0.0f : 1.0f;
            double M511 = 0, M512 = 0;
            for (int k = 1; k < 512; k++) {
                double fd = (double)k * 48000.0 / 1024.0;
                float ff = (float)k * 48000.0f / 1024.0f;
                if (m==0 || m==3 || m==4 || m==8 || m==10 || m==12 || m==13 || m==14) {
                    double hp = (m==8) ? (pow(fd/800.0,4.0)/(1.0+pow(fd/800.0,4.0))) : (1.0/(1.0+pow(800.0/fd,4.0)));
                    double lp = 1.0 / (1.0 + pow(fd/9000.0, 4.0));
                    double M = (m==10) ? (1.0/((1.0+pow(800.0/fd,4.0))*(1.0+pow(fd/9000.0,4.0)))) : (hp * lp);
                    if (k == 511) M511 = M;
                    if (m == 12) {
                        if (ch == 0) {
                            double r1 = hp*((double)Wr[k]-1.0)+1.0, i1 = hp*(double)Wi[k];
                            r512[k] = (float)(lp*(r1-1.0)+1.0); i512[k] = (float)(lp*i1);
                        } else { r512[k]=(float)(lp*(hp*(double)Wr[k])); i512[k]=(float)(lp*(hp*(double)Wi[k])); }
                    } else {
                        if (ch == 0) { r512[k] = (float)(M*((double)Wr[k]-1.0)+1.0); i512[k] = (float)(M*(double)Wi[k]); }
                        else { r512[k] = (float)(M*(double)Wr[k]); i512[k] = (float)(M*(double)Wi[k]); }
                    }
                } else {
                    float hp, lp, M;
                    if (m == 6) {
                        double hpd = 1.0/(1.0+pow(800.0/fd,4.0)), lpd = 1.0/(1.0+pow(fd/9000.0,4.0));
                        M = (float)(hpd * lpd);
                        hp = (float)hpd; lp = (float)lpd;
                    } else {
                        hp = (m==7) ? (powf(ff/800.0f,4.0f)/(1.0f+powf(ff/800.0f,4.0f))) : (1.0f/(1.0f+powf(800.0f/ff,4.0f)));
                        lp = 1.0f / (1.0f + powf(ff/9000.0f, 4.0f));
                        M = (m==9) ? (1.0f/((1.0f+powf(800.0f/ff,4.0f))*(1.0f+powf(ff/9000.0f,4.0f)))) : (hp * lp);
                    }
                    if (k == 511) M511 = M;
                    if (m == 11) {
                        if (ch == 0) {
                            float r1 = hp*(Wr[k]-1.0f)+1.0f, i1 = hp*Wi[k];
                            r512[k] = lp*(r1-1.0f)+1.0f; i512[k] = lp*i1;
                        } else { r512[k]=lp*(hp*Wr[k]); i512[k]=lp*(hp*Wi[k]); }
                    } else {
                        if (ch == 0) { r512[k] = M*(Wr[k]-1.0f)+1.0f; i512[k] = M*Wi[k]; }
                        else { r512[k] = M*Wr[k]; i512[k] = M*Wi[k]; }
                    }
                }
            }
            M512 = (1.0/(1.0+pow(800.0/24000.0,4.0))) * (1.0/(1.0+pow(24000.0/9000.0,4.0)));
            if (m == 2 || m == 3) {
                i512[0] = (ch == 0) ? (float)(M511 * (double)w_nyq + (1.0 - M511)) : (float)(M511 * (double)w_nyq);
            } else if (m == 4 || m == 5) {
                i512[0] = (ch == 0) ? (float)(M512 * (double)w_nyq + (1.0 - M512)) : (float)(M512 * (double)w_nyq);
            } else if (m == 13) {
                i512[0] = (ch ? +1.0f : -1.0f) * hypotf(r512[511], i512[511]);
            } else if (m == 14) {
                i512[0] = r512[511];
            } else if (m == 15) {
                i512[0] = (ch == 0) ? (float)(M511 * (double)hypotf(Wr[511],Wi[511]) + (1.0 - M511)) : (float)(M511 * (double)hypotf(Wr[511],Wi[511]));
            } else {
                i512[0] = (ch ? +1.0f : -1.0f) * hypotf(r512[511], i512[511]);
            }

            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            DSPSplitComplex O={o512r,o512i}; vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            float sc=1.0f/1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            conv1536_sh256(h1k, out512);
            int eq=0, mu=0; float mx=0;
            for (int i=193; i<512; i++) {
                uint32_t ua, ub; memcpy(&ua,&ref[i],4); memcpy(&ub,&out512[i],4);
                if(ua==ub) eq++;
                else { float d=fabsf(ref[i]-out512[i]); if(d>mx)mx=d; if((ua>>31)==(ub>>31)){int u=abs((int)ua-(int)ub); if(u>mu)mu=u;} }
            }
            printf("  %-50s | eq=%3d/319 mu=%7d mx=%.2e\n", names[m], eq, mu, mx);
        }
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
