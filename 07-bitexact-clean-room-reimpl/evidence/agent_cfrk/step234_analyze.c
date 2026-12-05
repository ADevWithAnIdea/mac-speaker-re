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
    double det_c[30]; const double fcs[3]={7000,7000,13000}; const int ords[3]={4,4,2},ks[3]={0,1,0},ishps[3]={1,1,0};
    for(int s=0;s<3;s++){
        double K=tan(M_PI*fcs[s]/48000.0), K2=K*K, c=2.0*sin(M_PI*(2*ks[s]+1)/(2.0*ords[s])), norm=1.0/(1.0+c*K+K2);
        double b0=(ishps[s]?1.0:K2)*norm, b1=(ishps[s]?-2.0:2.0)*b0, a1=2.0*(K2-1.0)*norm, a2=(1.0-c*K+K2)*norm;
        for(int ch=0;ch<2;ch++){det_c[s*10+ch*5]=b0;det_c[s*10+ch*5+1]=b1;det_c[s*10+ch*5+2]=b0;det_c[s*10+ch*5+3]=a1;det_c[s*10+ch*5+4]=a2;}
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float sat_poly[4]={-u2f(0x3e1d1a7fu),0,u2f(0x3f818043u),0}, sat_clamp=u2f(0x403dc28fu);
    const double ONE = (double)(1.0f + 1e-6f);
    float bpL[512], bpR[512];

    for (int k=0; k<40; k++) {
        vDSP_biquadm_ResetState(det);
        float *base = xin + (size_t)k * 16 * 512;
        for (int b=0; b<16; b++) {
            const float *ins[2] = { base + b*512, base + b*512 };
            float *outs[2] = { bpL, bpR };
            vDSP_biquadm(det, ins, 1, outs, 1, 512);
        }
        float *x = base + 15*512;
        float *y = yout + (size_t)k * 512;
        float e, b_e;
        vDSP_svesq(x, 1, &e, 512);
        vDSP_svesq(bpL, 1, &b_e, 512);
        float rf = sqrtf(e / 512.0f), rb = sqrtf(b_e / 512.0f);
        double d_exact = 20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6);
        float d_f32 = (float)d_exact;
        float rat_f = rb / (rf + 1e-6f) + 1e-6f, one = 1.0f, d_vdb = 0;
        vDSP_vdbcon(&rat_f, 1, &one, &d_vdb, 1, 1, 1);

        double s_db = 0.5 * (d_exact + 30.0); if(s_db>0)s_db=0; else if(s_db<-5)s_db=-5;
        float sf_est = (float)(pow(10.0, s_db / 20.0) * ONE);
        uint32_t hit = 0; int cnt = 0;
        for (int du=-40; du<=40; du++) {
            float sf = u2f(f2u(sf_est) + (uint32_t)du), inv_sf = 1.0f / sf;
            float w[512];
            for (int i=0;i<512;i++) { float u=x[i]*sf; if(u>sat_clamp)u=sat_clamp; else if(u<-sat_clamp)u=-sat_clamp; w[i]=u; }
            vDSP_vpoly(sat_poly, 1, w, 1, w, 1, 512, 3);
            int bd=0; for(int i=0;i<512;i++) if(f2u(w[i]*inv_sf) != f2u(y[i])) { bd=1; break; }
            if (!bd) { if(!cnt) hit = f2u(sf); cnt++; }
        }
        /* Compare hit against: d_exact, d_f32, d_vdb (steady state: D == d_blk? Wait: check fixed point of fmaf(1-r, d-D, D)!) */
        float r = expf(-512.0f/4800.0f), omr = 1.0f - r;
        float Df_ex = d_f32, Df_vdb = d_vdb;
        /* Fixed point when approaching from BELOW (since ratios_db is INCREASING!) */
        float D_lo = -120.0f;
        for (int it=0; it<300; it++) D_lo = fmaf(omr, d_f32 - D_lo, D_lo);
        float D_vdb_lo = -120.0f;
        for (int it=0; it<300; it++) D_vdb_lo = fmaf(omr, d_vdb - D_vdb_lo, D_vdb_lo);

        float sf_d_ex  = (float)(pow(10.0, fmax(-5.0, fmin(0.0, 0.5*((double)D_lo+30.0)))/20.0) * ONE);
        float sf_d_vdb = (float)(pow(10.0, fmax(-5.0, fmin(0.0, 0.5*((double)D_vdb_lo+30.0)))/20.0) * ONE);
        float sf_exact = (float)(pow(10.0, s_db/20.0) * ONE);
        double D_req = 2.0*(20.0*log10((double)u2f(hit)/ONE)) - 30.0;
        printf("k=%2d cnt=%d hit=0x%08x | d_ex=%.7f d_vdb=%.7f D_lo=%.7f D_req=%.7f | du(ex)=%+3d du(Dlo)=%+3d du(vdb)=%+3d | Dr-dex=%+.2e\n",
               k, cnt, hit, d_exact, d_vdb, D_lo, D_req,
               (int)f2u(sf_exact)-(int)hit, (int)f2u(sf_d_ex)-(int)hit, (int)f2u(sf_d_vdb)-(int)hit,
               D_req - d_exact);
    }
    return 0;
}
