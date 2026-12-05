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
    double fs = 48000.0;
    FILE *fi8 = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff/04_XTC.f32", "rb");
    FILE *fr8 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/tone2_s8_v025_ref.f32", "rb");
    fseek(fr8, 0, SEEK_END); size_t nf = ftell(fr8)/8; rewind(fr8);
    float *xin = malloc(nf*8), *xref = malloc(nf*8);
    fread(xin, 4, nf*2, fi8); fread(xref, 4, nf*2, fr8); fclose(fi8); fclose(fr8);

    double pt_m = 0.44221925735473633, u = 0.25 / pt_m;
    double f0 = 400.0 * pow(374.1657409667969 / 400.0, u);
    double g_db = 18.0 + u * (8.0 - 18.0);
    double ratio = 2.5, thresh = -14.695173263549805;
    double slope = 1.0 - 1.0/ratio, t_lo = thresh - g_db/slope, G_max = pow(10.0, g_db/20.0);
    double K = 2.0 * M_PI * f0 / fs;

    /* Run our current model and save per-block G, gin, kp_old, kp_new */
    double Ksc = tan(M_PI*f0/fs), dsc = 1.0 + Ksc/0.7071067811865476 + Ksc*Ksc;
    double sb0 = Ksc*Ksc/dsc, sb1 = 2*sb0, sb2 = sb0, sa1 = 2*(Ksc*Ksc-1)/dsc, sa2 = (1-Ksc/0.7071067811865476+Ksc*Ksc)/dsc;
    double *sc = malloc(nf*8); double sz1=0, sz2=0;
    for(size_t i=0;i<nf;i++){double xs=(double)xin[2*i]+(double)xin[2*i+1]; double y=sb0*xs+sz1; sz1=sb1*xs-sa1*y+sz2; sz2=sb2*xs-sa2*y; sc[i]=y;}

    double p[4] = {10.81, 45.66, 170.20, 596.00};
    double ca[2], cb[2];
    for(int k=0;k<2;k++){double ta=tan(M_PI*p[2*k]/fs), tb=tan(M_PI*p[2*k+1]/fs); ca[k]=(1-ta)/(1+ta); cb[k]=(1-tb)/(1+tb);}
    float *gin = malloc(nf*4), *gout = malloc(nf*4);
    double xa[2]={0},ya[2]={0},xb[2]={0},yb[2]={0}, env2=0;
    float cur_gt = (float)G_max;
    for(size_t i=0;i<nf;i++){
        double va=sc[i], vb=sc[i];
        for(int s=0;s<2;s++){double y=xa[s]+ca[s]*(ya[s]-va);xa[s]=va;ya[s]=y;va=y;}
        for(int s=0;s<2;s++){double y=xb[s]+cb[s]*(yb[s]-vb);xb[s]=vb;yb[s]=y;vb=y;}
        env2=0.5*(va*va+vb*vb);
        if((i&15)==0){
            double lv=10*log10(env2+1e-30)-3.010299956639812;
            double cl=slope*(sk(thresh-lv,4.0)-sk(t_lo-lv,4.0));
            cur_gt=(float)pow(10.0,cl/20.0);
        }
        gin[i]=cur_gt;
    }
    double Kl = tan(M_PI*20.0/fs), dl = 1 + Kl/0.651 + Kl*Kl;
    double clp[5] = {(float)(Kl*Kl/dl), (float)(2*Kl*Kl/dl), (float)(Kl*Kl/dl),
                     (float)(2*(Kl*Kl-1)/dl), (float)((1-Kl/0.651+Kl*Kl)/dl)};
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(clp, 1, 1);
    float w1[512], w2[512]; for(int k=0;k<512;k++) w1[k]=1.0f;
    const float *ins[1]={w1}; float *outs[1]={w2};
    for(int b=0;b<16;b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
    for(size_t pos=0;pos<nf;pos+=512){size_t m=(pos+512<=nf)?512:(nf-pos); const float *pi[1]={gin+pos}; float *po[1]={gout+pos}; vDSP_biquadm(st,pi,1,po,1,(vDSP_Length)m);}
    vDSP_biquadm_DestroySetup(st);

    /* Fit (kp_ora, G_ora) per 512-block around blk 440..448, 297..304, 185..193!
     * For a fixed kp, run LP1(kp) from 2048 samples before the block and solve optimal G! */
    int ranges[3][2] = {{440, 449}, {297, 305}, {185, 194}};
    for (int r = 0; r < 3; r++) {
        printf("\n=== Region blk %d..%d ===\n", ranges[r][0], ranges[r][1]-1);
        for (int b = ranges[r][0]; b < ranges[r][1]; b++) {
            size_t pos = (size_t)b * 512;
            double gm=0, ginm=0;
            for(size_t k=0;k<512;k++){gm+=gout[pos+k]; ginm+=gin[pos+k];}
            gm/=512; ginm/=512;

            /* Grid search kp in [0.005, 0.10] to minimize SSE on block b! */
            double best_sse = 1e9, best_kp = 0, best_G = 1;
            for (int ik = 0; ik <= 200; ik++) {
                double kp = 0.005 * pow(20.0, ik / 200.0);
                double pb0 = kp/(1+kp), pa1 = (kp-1)/(1+kp);
                double zL=0, zR=0;
                size_t st_i = (pos > 2048) ? (pos - 2048) : 0;
                for (size_t i = st_i; i < pos; i++) {
                    double l = pb0*xin[2*i]+zL; zL=pb0*xin[2*i]-pa1*l;
                    double rr = pb0*xin[2*i+1]+zR; zR=pb0*xin[2*i+1]-pa1*rr;
                }
                double lL[512], lR[512], num=0, den=0;
                for (size_t k = 0; k < 512; k++) {
                    size_t i = pos + k;
                    double l = pb0*xin[2*i]+zL; zL=pb0*xin[2*i]-pa1*l; lL[k]=l;
                    double rr = pb0*xin[2*i+1]+zR; zR=pb0*xin[2*i+1]-pa1*rr; lR[k]=rr;
                    num += (xref[2*i]-xin[2*i])*l + (xref[2*i+1]-xin[2*i+1])*rr;
                    den += l*l + rr*rr;
                }
                double Gfit = 1.0 + num/(den + 1e-30);
                double sse = 0;
                for (size_t k = 0; k < 512; k++) {
                    size_t i = pos + k;
                    double eL = (xin[2*i] + (Gfit-1)*lL[k]) - xref[2*i];
                    double eR = (xin[2*i+1] + (Gfit-1)*lR[k]) - xref[2*i+1];
                    sse += eL*eL + eR*eR;
                }
                if (sse < best_sse) { best_sse = sse; best_kp = kp; best_G = Gfit; }
            }
            /* Note: K / best_kp = effective G_pole! */
            printf("  blk %3d: G_mod=%.4f gin=%.4f | best_G=%.4f best_kp=%.5f (K/kp=%.3f, K/G=%.5f) | fit_sse=%.3e\n",
                   b, gm, ginm, best_G, best_kp, K/best_kp, K/gm, best_sse);
        }
    }
    return 0;
}
