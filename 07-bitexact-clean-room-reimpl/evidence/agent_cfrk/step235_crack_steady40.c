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

    /* Extract exact oracle hit for all 40 steps */
    uint32_t hits[40];
    for (int k=0; k<40; k++) {
        float *x = xin + (size_t)k*16*512 + 15*512;
        float *y = yout + (size_t)k*512;
        /* find rough sf from max |x| */
        int bi = 0; for (int i=1;i<512;i++) if(fabsf(x[i])>fabsf(x[bi])) bi=i;
        double val = ((double)u2f(0x3f818043u) - (double)y[bi]/(double)x[bi]) / ((double)u2f(0x3e1d1a7fu)*(double)x[bi]*(double)x[bi]);
        float sf0 = (float)sqrt(val > 0 ? val : 0.25);
        hits[k] = 0;
        for (int du=-200; du<=200; du++) {
            float sf = u2f(f2u(sf0)+(uint32_t)du), inv_sf = 1.0f/sf, w[512];
            for (int i=0;i<512;i++){float u=x[i]*sf;if(u>sat_clamp)u=sat_clamp;else if(u<-sat_clamp)u=-sat_clamp; w[i]=u;}
            vDSP_vpoly(sat_poly,1,w,1,w,1,512,3);
            int bd=0; for(int i=0;i<512;i++) if(f2u(w[i]*inv_sf)!=f2u(y[i])){bd=1;break;}
            if (!bd) { hits[k] = f2u(sf); break; }
        }
    }

    /* Check filter coeff variants:
     * cm=0: double bilinear -> vDSP_biquadm
     * cm=1: float32 Proakis/Mitra -> vDSP_biquadm
     * cm=2: float32 tanf bilinear -> vDSP_biquadm
     * cm=3: RBJ float32 (sinf/cosf) -> vDSP_biquadm
     * cm=4: double bilinear -> vDSP_biquadD
     */
    double det_c[4][30];
    const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        /* 0: double bilinear */
        double K=tan(M_PI*fcs[s]/48000.0), K2=K*K, c=2.0*sin(M_PI*(2*ks[s]+1)/(2.0*ords[s])), norm=1.0/(1.0+c*K+K2);
        double b0=(ishps[s]?1.0:K2)*norm, b1=(ishps[s]?-2.0:2.0)*b0, a1=2.0*(K2-1.0)*norm, a2=(1.0-c*K+K2)*norm;
        /* 1: Proakis/Mitra float32 */
        float w0f = (float)(2.0*M_PI*fcs[s]/48000.0), cw=cosf(w0f), sw=sinf(w0f);
        float sp = (float)sin((2*ks[s]+1)*M_PI/(2.0*ords[s]));
        float a2p = fmaf(-sp,sw,1.0f)/fmaf(sp,sw,1.0f), a1p = -(1.0f+a2p)*cw;
        float b0p = ishps[s]?(((1.0f-a1p)+a2p)*0.25f):(((1.0f+a2p)+a1p)*0.25f), b1p = ishps[s]?(-2.0f*b0p):(2.0f*b0p);
        /* 2: tanf bilinear float32 */
        float Kf = tanf((float)M_PI*(float)fcs[s]/48000.0f), K2f=Kf*Kf, cf=2.0f*sinf((float)M_PI*(float)(2*ks[s]+1)/(2.0f*(float)ords[s]));
        float nf_ = 1.0f/(1.0f+cf*Kf+K2f);
        float b0t=(ishps[s]?1.0f:K2f)*nf_, b1t=(ishps[s]?-2.0f:2.0f)*b0t, a1t=2.0f*(K2f-1.0f)*nf_, a2t=(1.0f-cf*Kf+K2f)*nf_;
        /* 3: RBJ double */
        double w0d=2.0*M_PI*fcs[s]/48000.0, cwd=cos(w0d), swd=sin(w0d), Qd=1.0/c, alp=swd/(2.0*Qd), a0r=1.0+alp;
        double b0r=(ishps[s]?(1.0+cwd):(1.0-cwd))*0.5/a0r, b1r=(ishps[s]?-(1.0+cwd):(1.0-cwd))/a0r, a1r=-2.0*cwd/a0r, a2r=(1.0-alp)/a0r;
        double cs[4][5] = {
            {b0,b1,b0,a1,a2}, {b0p,b1p,b0p,a1p,a2p}, {b0t,b1t,b0t,a1t,a2t}, {b0r,b1r,b0r,a1r,a2r}
        };
        for(int m=0;m<4;m++) for(int ch=0;ch<2;ch++) for(int j=0;j<5;j++) det_c[m][s*10+ch*5+j]=cs[m][j];
    }

    float e_a[40], b_a[4][40], rms_a[40], brms_a[4][40];
    for (int m=0; m<4; m++) {
        vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c[m], 3, 2);
        float bpL[512], bpR[512];
        for (int k=0; k<40; k++) {
            vDSP_biquadm_ResetState(det);
            float *base = xin + (size_t)k*16*512;
            for (int b=0; b<16; b++) {
                const float *ins[2]={base+b*512, base+b*512}; float *outs[2]={bpL, bpR};
                vDSP_biquadm(det, ins, 1, outs, 1, 512);
            }
            if (m==0) { vDSP_svesq(base+15*512,1,&e_a[k],512); vDSP_rmsqv(base+15*512,1,&rms_a[k],512); }
            vDSP_svesq(bpL,1,&b_a[m][k],512);
            vDSP_rmsqv(bpL,1,&brms_a[m][k],512);
        }
    }

    /* Sweep cm(0..3) x rms(0:svesq, 1:rmsqv) x db(0:d_log10, 1:f_log10f, 2:vdbcon_amp, 3:vdbcon_pwr, 4:10*log10f, 5:8.68589*logf, 6:6.0206*log2f)
     *       x sm(0:fmaf(omr,d-D,D), 1:D+omr*(d-D), 2:r*D+omr*d, 3:fmaf(r,D,omr*d), 4:fmaf(omr,d,r*D))
     *       x sf_fn(0:dpow*ONE, 1:dpow_f32div*ONE, 2:powf*(1+1e-6f))
     */
    int best = 0;
    for (int cm=0; cm<4; cm++)
    for (int rm=0; rm<2; rm++)
    for (int dbm=0; dbm<7; dbm++)
    for (int smm=0; smm<5; smm++)
    for (int sfm=0; sfm<2; sfm++) {
        int exact = 0, max_du = 0;
        float D = 0.0f; /* start at 0, then run 200 blocks per step k=0..39 just like oracle! */
        for (int k=0; k<40; k++) {
            float rf = (rm==0) ? sqrtf(e_a[k]/512.0f) : rms_a[k];
            float rb = (rm==0) ? sqrtf(b_a[cm][k]/512.0f) : brms_a[cm][k];
            float msf = e_a[k]/512.0f, msb = b_a[cm][k]/512.0f;
            float d = 0, one = 1.0f;
            float rat = rb/(rf+1e-6f) + 1e-6f;
            if (dbm==0) d = (float)(20.0*log10((double)rb/((double)rf+1e-6)+1e-6));
            else if (dbm==1) d = 20.0f*log10f(rat);
            else if (dbm==2) vDSP_vdbcon(&rat,1,&one,&d,1,1,1);
            else if (dbm==3) { float pr=msb/(msf+1e-12f)+1e-12f; vDSP_vdbcon(&pr,1,&one,&d,1,1,0); }
            else if (dbm==4) d = 10.0f*log10f(msb/(msf+1e-12f)+1e-12f);
            else if (dbm==5) d = 8.685889638065035f*logf(rat);
            else d = 6.020599913279624f*log2f(rat);

            float r = expf(-512.0f/4800.0f), omr = 1.0f - r;
            for (int it=0; it<200; it++) {
                if (smm==0) D = fmaf(omr, d - D, D);
                else if (smm==1) D = D + omr*(d - D);
                else if (smm==2) D = r*D + omr*d;
                else if (smm==3) D = fmaf(r, D, omr*d);
                else D = fmaf(omr, d, r*D);
            }
            float s_db = 0.5f*(D+30.0f); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
            float sf = (sfm==0)
                ? (float)(pow(10.0, (double)s_db/20.0)*ONE)
                : (float)(pow(10.0, (double)(s_db/20.0f))*ONE);
            int du = abs((int)f2u(sf) - (int)hits[k]);
            if (du == 0) exact++;
            if (du > max_du) max_du = du;
        }
        if (exact > best) best = exact;
        if (exact >= 26) {
            printf("cm=%d rm=%d db=%d sm=%d sf=%d -> exact=%2d/40  max_du=%d\n", cm, rm, dbm, smm, sfm, exact, max_du);
        }
    }
    printf("Best exact: %d / 40\n", best);
    return 0;
}
