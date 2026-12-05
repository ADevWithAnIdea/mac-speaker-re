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
    size_t ni=0, no=0;
    float *xin = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/steady40_in.f32", &ni);
    float *yout = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/steady40_out.f32", &no);
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);
    const double ONE = (double)(1.0f + 1e-6f);
    double det_c[30]; const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        float w0f = (float)(2.0*M_PI*fcs[s]/48000.0), cw=cosf(w0f), sw=sinf(w0f);
        float sp = (float)sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
        float a2p = fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1p = -(1.0f+a2p)*cw;
        float b0p = ishps[s]?(((1.0f-a1p)+a2p)*0.25f):(((1.0f+a2p)+a1p)*0.25f), b1p = ishps[s]?(-2.0f*b0p):(2.0f*b0p);
        for(int ch=0;ch<2;ch++){det_c[s*10+ch*5]=b0p;det_c[s*10+ch*5+1]=b1p;det_c[s*10+ch*5+2]=b0p;det_c[s*10+ch*5+3]=a1p;det_c[s*10+ch*5+4]=a2p;}
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float bpL[512], bpR[512];
    float Ds[40]; uint32_t hits[40];
    float D = 0.0f;
    for (int k=0; k<40; k++) {
        vDSP_biquadm_ResetState(det);
        float *base = xin + (size_t)k*16*512;
        for (int b=0; b<16; b++) { const float *ins[2]={base+b*512,base+b*512}; float *outs[2]={bpL,bpR}; vDSP_biquadm(det,ins,1,outs,1,512); }
        float *x = base+15*512, *y = yout+(size_t)k*512;
        float e, b_e; vDSP_svesq(x,1,&e,512); vDSP_svesq(bpL,1,&b_e,512);
        float rf=sqrtf(e/512.0f), rb=sqrtf(b_e/512.0f);
        float d = 20.0f * log10f(rb/(rf+1e-6f) + 1e-6f);
        float r = expf(-512.0f/4800.0f), omr = 1.0f - r;
        for (int it=0; it<200; it++) D = fmaf(omr, d - D, D);
        Ds[k] = D;
        float s_db = 0.5f*(D+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        float sf = (float)(pow(10.0, (double)s_db/20.0)*ONE);
        hits[k] = 0;
        for (int du=-40; du<=40; du++) {
            float s = u2f(f2u(sf)+(uint32_t)du), is = 1.0f/s, w[512];
            for(int i=0;i<512;i++){float u=x[i]*s;if(u>sat_clamp)u=sat_clamp;else if(u<-sat_clamp)u=-sat_clamp;w[i]=u;}
            vDSP_vpoly(sat_poly,1,w,1,w,1,512,3);
            int bd=0; for(int i=0;i<512;i++) if(f2u(w[i]*is)!=f2u(y[i])){bd=1;break;}
            if(!bd){hits[k]=f2u(s);break;}
        }
    }
    /* Test on the 35 steps where D is NOT off by 1 ULP_D (exclude k=10,15,23,24,35) */
    const char *names[] = {
        "0: (float)(pow(10, s_db/20.0) * ONE)",
        "1: (float)pow(10, s_db/20.0) * (1.0f+1e-6f)",
        "2: powf(10.0f, s_db/20.0f) * (1.0f+1e-6f)",
        "3: __exp10f(s_db/20.0f) * (1.0f+1e-6f)",
        "4: expf(s_db*0.11512925465f) * (1.0f+1e-6f)",
        "5: exp2f(s_db*0.16609640474f) * (1.0f+1e-6f)",
        "6: powf(10.0f, (s_db + 8.6858896e-6f)/20.0f)",
        "7: (float)(pow(10, (double)(s_db/20.0f)) * ONE)",
        "8: (float)(pow(10, (double)(s_db*0.05f)) * ONE)",
        "9: (float)(exp((double)(s_db*0.11512925465f)) * ONE)",
        "10: (float)(exp2((double)(s_db*0.16609640474f)) * ONE)",
        "11: (float)(pow(10, (double)s_db/20.0) * (1.0 + 1e-6))",
        "12: (float)((double)powf(10.0f, s_db/20.0f) * ONE)",
        "13: (float)((double)expf(s_db*0.11512925465f) * ONE)",
        "14: (float)((double)exp2f(s_db*0.16609640474f) * ONE)",
        "15: (float)(1.0 / (pow(10, -(double)s_db/20.0) / ONE))",
    };
    for (int m=0; m<16; m++) {
        int ex = 0, ex35 = 0;
        for (int k=0; k<40; k++) {
            float s_db = 0.5f*(Ds[k]+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
            float sf = 0;
            switch(m) {
                case 0: sf = (float)(pow(10.0, (double)s_db/20.0)*ONE); break;
                case 1: sf = (float)pow(10.0, (double)s_db/20.0)*(1.0f+1e-6f); break;
                case 2: sf = powf(10.0f, s_db/20.0f)*(1.0f+1e-6f); break;
                case 3: sf = __exp10f(s_db/20.0f)*(1.0f+1e-6f); break;
                case 4: sf = expf(s_db*0.11512925465f)*(1.0f+1e-6f); break;
                case 5: sf = exp2f(s_db*0.16609640474f)*(1.0f+1e-6f); break;
                case 6: sf = powf(10.0f, (s_db + 8.6858896e-6f)/20.0f); break;
                case 7: sf = (float)(pow(10.0, (double)(s_db/20.0f))*ONE); break;
                case 8: sf = (float)(pow(10.0, (double)(s_db*0.05f))*ONE); break;
                case 9: sf = (float)(exp((double)(s_db*0.11512925465f))*ONE); break;
                case 10: sf = (float)(exp2((double)(s_db*0.16609640474f))*ONE); break;
                case 11: sf = (float)(pow(10.0, (double)s_db/20.0)*(1.0+1e-6)); break;
                case 12: sf = (float)((double)powf(10.0f, s_db/20.0f)*ONE); break;
                case 13: sf = (float)((double)expf(s_db*0.11512925465f)*ONE); break;
                case 14: sf = (float)((double)exp2f(s_db*0.16609640474f)*ONE); break;
                case 15: sf = (float)(1.0 / (pow(10.0, -(double)s_db/20.0)/ONE)); break;
            }
            if (f2u(sf) == hits[k]) {
                ex++;
                if (k!=10 && k!=15 && k!=23 && k!=24 && k!=35) ex35++;
            }
        }
        printf("m=%2d: %2d/40 (35-set: %2d/35) | %s\n", m, ex, ex35, names[m]);
    }
    return 0;
}
