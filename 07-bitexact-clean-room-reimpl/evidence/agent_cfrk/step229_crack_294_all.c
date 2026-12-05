#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static float *load_f32(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = (float *)malloc((size_t)sz); fread(p, 1, (size_t)sz, f); fclose(f); *out_n = (size_t)sz / 4; return p;
}
int main(void) {
    size_t n4=0, nr=0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &nr);
    size_t nf = n4/4; int nblk = (int)((nf+511)/512);
    float *xL=malloc(nf*4), *xR=malloc(nf*4);
    for (size_t i=0;i<nf;i++){xL[i]=in4[4*i+2]; xR[i]=in4[4*i+3];}
    double det_c[30]; const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        double K=tan(M_PI*fcs[s]/48000.0), K2=K*K, c=2.0*sin(M_PI*(2*ks[s]+1)/(2.0*ords[s])), norm=1.0/(1.0+c*K+K2);
        double b0=(ishps[s]?1.0:K2)*norm, b1=(ishps[s]?-2.0:2.0)*b0, a1=2.0*(K2-1.0)*norm, a2=(1.0-c*K+K2)*norm;
        for(int ch=0;ch<2;ch++){det_c[s*10+ch*5]=b0;det_c[s*10+ch*5+1]=b1;det_c[s*10+ch*5+2]=b0;det_c[s*10+ch*5+3]=a1;det_c[s*10+ch*5+4]=a2;}
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float *bpL=malloc(nf*4), *bpR=malloc(nf*4);
    for(size_t pos=0;pos<nf;pos+=512){size_t n=(nf-pos<512)?(nf-pos):512; const float *ins[2]={xL+pos,xR+pos}; float *outs[2]={bpL+pos,bpR+pos}; vDSP_biquadm(det,ins,1,outs,1,n);}
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);
    uint32_t sf_or_list[512]; int nt=0; float Df0=0;
    for(int b=0;b<nblk;b++){
        size_t pos=(size_t)b*512, n=(nf-pos<512)?(nf-pos):512;
        float eL,eR,bL,bR; vDSP_svesq(xL+pos,1,&eL,n); vDSP_svesq(xR+pos,1,&eR,n); vDSP_svesq(bpL+pos,1,&bL,n); vDSP_svesq(bpR+pos,1,&bR,n);
        float rf=sqrtf((eL+eR)/(float)(2*n)), rb=sqrtf((bL+bR)/(float)(2*n));
        float d_f=(float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
        float r=expf(-(float)n/4800.0f); Df0=fmaf(1.0f-r,d_f-Df0,Df0);
        float s_db=0.5f*(Df0+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        float sf0=(float)(pow(10.0,(double)s_db/20.0)*(double)(1.0f+1e-6f));
        uint32_t hit=0; int cnt=0;
        for(int du=-16;du<=16;du++){
            float sf=u2f(f2u(sf0)+(uint32_t)du), inv_sf=1.0f/sf, wL[512], wR[512];
            for(size_t i=0;i<n;i++){float uL=xL[pos+i]*sf;if(uL>sat_clamp)uL=sat_clamp;else if(uL<-sat_clamp)uL=-sat_clamp; float uR=xR[pos+i]*sf;if(uR>sat_clamp)uR=sat_clamp;else if(uR<-sat_clamp)uR=-sat_clamp; wL[i]=uL; wR[i]=uR;}
            vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3); vDSP_vpoly(sat_poly,1,wR,1,wR,1,n,3);
            int bd=0; for(size_t i=0;i<n;i++) if(f2u(wL[i]*inv_sf)!=f2u(ref[(pos+i)*2])||f2u(wR[i]*inv_sf)!=f2u(ref[(pos+i)*2+1])){bd=1;break;}
            if(!bd){if(!cnt)hit=f2u(sf); cnt++;}
        }
        if(cnt==1 && hit>0x3f0ff5a3u && hit<0x3f800008u) sf_or_list[nt++]=hit;
    }

    /* Check: what is the EXACT constant C = sf_or / pow(10, 0.5*(D0+30)/20) mean & min/max,
     * AND test 1/inv_sf, linear interpolation, and fine-grid C search! */
    const double ONE = (double)(1.0f + 1e-6f);
    double sumC = 0.0, minC = 1e9, maxC = -1e9;
    for (int i=0; i<nt; i++) {
        double D_req = 2.0*(20.0*log10((double)u2f(sf_or_list[i])/ONE)) - 30.0;
        float D0 = (float)D_req;
        double C = (double)u2f(sf_or_list[i]) / pow(10.0, (double)(0.5f*(D0+30.0f))/20.0);
        sumC += C; if (C<minC) minC=C; if (C>maxC) maxC=C;
    }
    printf("ONE = %.15f, mean C = %.15f, minC = %.15f, maxC = %.15f\n", ONE, sumC/nt, minC, maxC);

    /* Test:
     * A: sf = 1.0f / (float)(pow(10, -s_db/20) / ONE)
     * B: sf = 1.0f / ((float)pow(10, -s_db/20) / (1.0f+1e-6f))
     * C: sf = 1.0f / (powf(10.0f, -s_db/20.0f) / (1.0f+1e-6f))
     * D: sf = (float)(pow(10.0, (double)s_db / 20.0) / (double)(1.0f - 1e-6f))
     * E: sf = (float)(pow(10.0, (double)(0.5f*(D+30.0f)) / 20.0) * (double)C_test)
     * F: sf = powf(10.0f, s_db/20.0f) + ...
     * G: linear interp in linear domain? No, let's check max error of linear interp in linear domain!
     * H: S_det = 10^(s_db/20) via vvpowf / vvexpf / __exp10
     * I: sf = (float)(pow(10.0, (double)s_db/20.0)) + ...?
     * J: S_det = pow(10, (s_db + delta)/20) where delta is from 1+1e-6f in dB?
     */
    const char *names[] = {
        "A: 1.0f / (float)(pow(10, -s_db/20) / ONE)",
        "B: 1.0f / ((float)pow(10, -s_db/20) / (1+1e-6f))",
        "C: 1.0f / (powf(10, -s_db/20) / (1+1e-6f))",
        "D: (float)(pow(10, s_db/20) / (double)(1.0f-1e-6f))",
        "E: (float)(pow(10, s_db/20) * (double)u2f(0x3f800008))",
        "F: (float)(pow(10, s_db/20) * (double)u2f(0x3f800009))",
        "G: (float)(pow(10, s_db/20) * (double)u2f(0x3f800007))",
        "H: (float)(1.0 / (pow(10, -s_db/20) * (double)(1.0f-1e-6f)))",
        "I: 1.0f / (float)(pow(10, (double)(-s_db/20.0f)) / ONE)",
        "J: (float)(exp(s_db * (log(10)/20)) * ONE)",
        "K: (float)(__exp10((double)s_db / 20.0) * ONE)",
        "L: (float)(pow(10, (double)s_db / 20.0) / (1.0 - 1e-6))",
        "M: (float)(pow(10, (double)s_db / 20.0) + 1e-6 * pow(10, (double)s_db/20.0))",
        "N: (float)((float)pow(10, s_db/20.0) + (float)pow(10, s_db/20.0) * 1e-6f)",
        "O: (float)(pow(10, (double)s_db/20.0) * (double)1.0000009536743164f)",
        "P: 1.0f / (float)(1.0 / (pow(10, s_db/20.0) * ONE))",
        "Q: 1.0f / (float)((float)pow(10, -s_db/20.0) * (1.0f - 1e-6f))",
        "R: (float)(pow(10, (double)(0.5f*(D+30.0f))/20.0) * (double)(1.0f/(1.0f-1e-6f)))",
    };
    for (int m=0; m<18; m++) {
        int hits = 0;
        for (int i=0; i<nt; i++) {
            double D_req = 2.0*(20.0*log10((double)u2f(sf_or_list[i])/ONE)) - 30.0;
            float D0 = (float)D_req;
            int ok = 0;
            for (int d=-1; d<=1; d++) {
                float D = u2f(f2u(D0) + (uint32_t)d);
                float s_db = 0.5f*(D + 30.0f);
                float sf = 0;
                switch (m) {
                    case 0: sf = 1.0f / (float)(pow(10.0, -(double)s_db/20.0) / ONE); break;
                    case 1: sf = 1.0f / ((float)pow(10.0, -(double)s_db/20.0) / (1.0f+1e-6f)); break;
                    case 2: sf = 1.0f / (powf(10.0f, -s_db/20.0f) / (1.0f+1e-6f)); break;
                    case 3: sf = (float)(pow(10.0, (double)s_db/20.0) / (double)(1.0f-1e-6f)); break;
                    case 4: sf = (float)(pow(10.0, (double)s_db/20.0) * (double)u2f(0x3f800008u)); break;
                    case 5: sf = (float)(pow(10.0, (double)s_db/20.0) * (double)u2f(0x3f800009u)); break;
                    case 6: sf = (float)(pow(10.0, (double)s_db/20.0) * (double)u2f(0x3f800007u)); break;
                    case 7: sf = (float)(1.0 / (pow(10.0, -(double)s_db/20.0) * (double)(1.0f-1e-6f))); break;
                    case 8: sf = 1.0f / (float)(pow(10.0, (double)(-s_db/20.0f)) / ONE); break;
                    case 9: sf = (float)(exp((double)s_db * (log(10.0)/20.0)) * ONE); break;
                    case 10: sf = (float)(__exp10((double)s_db / 20.0) * ONE); break;
                    case 11: sf = (float)(pow(10.0, (double)s_db / 20.0) / (1.0 - 1e-6)); break;
                    case 12: { double p = pow(10.0, (double)s_db/20.0); sf = (float)(p + 1e-6*p); } break;
                    case 13: { float p = (float)pow(10.0, (double)s_db/20.0); sf = p + p * 1e-6f; } break;
                    case 14: sf = (float)(pow(10.0, (double)s_db/20.0) * (double)1.0000009536743164f); break;
                    case 15: sf = 1.0f / (float)(1.0 / (pow(10.0, (double)s_db/20.0) * ONE)); break;
                    case 16: sf = 1.0f / ((float)pow(10.0, -(double)s_db/20.0) * (1.0f - 1e-6f)); break;
                    case 17: sf = (float)(pow(10.0, (double)s_db/20.0) * (double)(1.0f/(1.0f-1e-6f))); break;
                }
                if (f2u(sf) == sf_or_list[i]) { ok = 1; break; }
            }
            if (ok) hits++;
        }
        printf("%2d: %3d/%3d | %s\n", m, hits, nt, names[m]);
    }

    /* WAIT A SECOND! Test: what if sf = (float)(S_det * blk_scale) + eps? Wait, at -5 dB sf_or=0x3f0ff5a3!
     * Check: what if S_det is stored in float32 OR computed by vForce vvpowf / vvexpf / vvpowsf? */
    int n_one = 1;
    int h_vvpow=0, h_vvexp=0, h_vvpows=0;
    for (int i=0; i<nt; i++) {
        double D_req = 2.0*(20.0*log10((double)u2f(sf_or_list[i])/ONE)) - 30.0;
        float D0 = (float)D_req;
        int ok1=0, ok2=0, ok3=0;
        for (int d=-1; d<=1; d++) {
            float D = u2f(f2u(D0) + (uint32_t)d);
            float s_db = 0.5f*(D + 30.0f);
            float base = 10.0f, ex = s_db / 20.0f, out1, out2, out3;
            float ex_e = s_db * 0.11512925464970229f;
            vvpowf(&out1, &ex, &base, &n_one);
            vvexpf(&out2, &ex_e, &n_one);
            vvpowsf(&out3, &ex, &base, &n_one);
            if (f2u((float)((double)out1 * ONE)) == sf_or_list[i]) ok1 = 1;
            if (f2u((float)((double)out2 * ONE)) == sf_or_list[i]) ok2 = 1;
            if (f2u((float)((double)out3 * ONE)) == sf_or_list[i]) ok3 = 1;
        }
        h_vvpow += ok1; h_vvexp += ok2; h_vvpows += ok3;
    }
    printf("vForce: vvpowf=%d/%d  vvexpf=%d/%d  vvpowsf=%d/%d\n", h_vvpow, nt, h_vvexp, nt, h_vvpows, nt);
    return 0;
}
