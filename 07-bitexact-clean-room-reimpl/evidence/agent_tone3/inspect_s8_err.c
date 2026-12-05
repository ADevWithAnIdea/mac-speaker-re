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

    double K = 2.0 * M_PI * f0 / fs;
    double kp_old = K/G_max, kp_new = K/G_max, zLo=0, zRo=0, zLn=0, zRn=0;
    double g_ring[1024], g_sum=0; int g_idx=0, g_cnt=0;
    int xf_len = 961, xf_pos = 961; double inv_xf = 1.0/960.0;

    for (size_t b = 0; b < 450; b++) {
        size_t pos = b * 512;
        for (size_t k=0;k<512;k++){
            double gv = gout[pos+k]; if (gv<0.2) gv=0.2;
            if (g_cnt<1024){g_ring[g_idx]=gv; g_sum+=gv; g_cnt++;}
            else {g_sum+=gv-g_ring[g_idx]; g_ring[g_idx]=gv;}
            g_idx=(g_idx+1)&1023;
        }
        if (xf_pos >= xf_len) {
            kp_new = K / (g_sum / (double)g_cnt);
            if (pos == 0) kp_old = kp_new;
            zLn = zLo; zRn = zRo;
            xf_pos = 0;
        }
        double pb0o=kp_old/(1+kp_old), pa1o=(kp_old-1)/(1+kp_old);
        double pb0n=kp_new/(1+kp_new), pa1n=(kp_new-1)/(1+kp_new);
        int show = (b == 187 || b == 188 || b == 300 || b == 444 || b == 445);
        if (show) printf("\n=== blk %zu (kp_old=%.5f kp_new=%.5f xf0=%d) ===\n", b, kp_old, kp_new, xf_pos);
        for (size_t k=0;k<512;k++){
            size_t i = pos + k;
            double xL=xin[2*i], xR=xin[2*i+1], G=gout[i];
            double lo=pb0o*xL+zLo; zLo=pb0o*xL-pa1o*lo;
            double ro=pb0o*xR+zRo; zRo=pb0o*xR-pa1o*ro;
            double lL=lo, lR=ro;
            if (xf_pos < xf_len) {
                double ln=pb0n*xL+zLn; zLn=pb0n*xL-pa1n*ln;
                double rn=pb0n*xR+zRn; zRn=pb0n*xR-pa1n*rn;
                double uu=xf_pos*inv_xf, ww=uu*uu;
                lL=lo+ww*(ln-lo); lR=ro+ww*(rn-ro);
                xf_pos++;
                if (xf_pos == xf_len) { kp_old=kp_new; pb0o=pb0n; pa1o=pa1n; zLo=zLn; zRo=zRn; }
            }
            double oL = xL + (G-1)*lL, eL = oL - xref[2*i];
            if (show && (k % 32 == 0)) {
                /* Implied oracle G_sample assuming lL is exact: */
                double g_imp = (fabs(lL) > 0.02) ? (1.0 + (xref[2*i] - xL) / lL) : 0.0;
                printf("  k=%3zu: xL=%+.4f lL=%+.4f | G_mod=%.4f gin=%.4f G_imp=%.4f | oL=%+.5f ref=%+.5f err=%+.5f\n",
                       k, xL, lL, G, gin[i], g_imp, oL, xref[2*i], eL);
            }
        }
    }
    return 0;
}
