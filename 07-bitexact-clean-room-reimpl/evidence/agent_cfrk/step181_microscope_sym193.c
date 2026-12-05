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
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = (float *)malloc((size_t)sz);
    fread(p, 1, (size_t)sz, f); fclose(f);
    *out_n = (size_t)sz / 4;
    return p;
}

int main(void) {
    size_t ns = 0, nsr = 0;
    float *sym = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/hf_sym_193.f32", &ns);
    float *sref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_sym_193.f32", &nsr);
    size_t nsf = ns / 2;
    int nblk = (int)((nsf + 511) / 512);
    float *sL = malloc(nsf*4), *sR = malloc(nsf*4);
    for (size_t i = 0; i < nsf; i++) { sL[i] = sym[2*i]; sR[i] = sym[2*i+1]; }

    /* Run vDSP_biquadm (cm=0 Proakis/Mitra) */
    double det_c[30];
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float fcs[3] = {7000.0f, 7000.0f, 13000.0f};
    const int ords[3] = {4, 4, 2}, ks[3] = {0, 1, 0}, ishps[3] = {1, 1, 0};
    for (int s = 0; s < 3; s++) {
        float w0 = 2.0f * PIf * fcs[s] / 48000.0f, cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin((2 * ks[s] + 1) * PId / (2.0 * ords[s]));
        float a2f = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1f = -(1.0f + a2f) * cw;
        float b0f = ishps[s] ? (((1.0f - a1f) + a2f) * 0.25f) : (((1.0f + a2f) + a1f) * 0.25f);
        float b1f = ishps[s] ? (-2.0f * b0f) : (2.0f * b0f);
        for (int c = 0; c < 2; c++) {
            det_c[s*10+c*5+0]=b0f; det_c[s*10+c*5+1]=b1f; det_c[s*10+c*5+2]=b0f;
            det_c[s*10+c*5+3]=a1f; det_c[s*10+c*5+4]=a2f;
        }
    }
    vDSP_biquadm_Setup det = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    float *bpL = malloc(nsf*4), *bpR = malloc(nsf*4);
    for (size_t pos = 0; pos < nsf; pos += 512) {
        size_t n = (nsf - pos < 512) ? (nsf - pos) : 512;
        const float *ins[2] = {sL+pos, sR+pos}; float *outs[2] = {bpL+pos, bpR+pos};
        vDSP_biquadm(det, ins, 1, outs, 1, n);
    }

    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);
    float Df = 0.0f;
    double Dd = 0.0;
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (nsf - pos < 512) ? (nsf - pos) : 512;
        float eL=0, eR=0, b1=0, b2=0;
        vDSP_svesq(sL+pos,1,&eL,n); vDSP_svesq(sR+pos,1,&eR,n);
        vDSP_svesq(bpL+pos,1,&b1,n); vDSP_svesq(bpR+pos,1,&b2,n);
        float rf = sqrtf((eL+eR)/(float)(2*n)), rb = sqrtf((b1+b2)/(float)(2*n));
        double d_d = 20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6);
        float d_f = (float)d_d;
        float r = expf(-(float)n / 4800.0f);
        Df = fmaf(1.0f - r, d_f - Df, Df);
        double rd = exp(-(double)n / 4800.0);
        Dd = rd * Dd + (1.0 - rd) * d_d;

        float s_db = 0.5f * (Df + 30.0f);
        if (s_db > 0.0f) s_db = 0.0f; else if (s_db < -5.0f) s_db = -5.0f;
        float sf0 = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));

        /* Find exact oracle sf */
        int found_du = 999;
        for (int du = -12; du <= 12; du++) {
            float sf = u2f(f2u(sf0) + (uint32_t)du);
            float inv_sf = 1.0f / sf;
            float wL[512];
            for (size_t i=0;i<n;i++) {
                float uL=sL[pos+i]*sf; if(uL>sat_clamp)uL=sat_clamp; else if(uL<-sat_clamp)uL=-sat_clamp;
                wL[i]=uL;
            }
            vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3);
            int bd = 0;
            for (size_t i=0;i<n;i++) if (f2u(wL[i]*inv_sf) != f2u(sref[(pos+i)*2])) { bd = 1; break; }
            if (!bd) { found_du = du; break; }
        }
        if ((b >= 152 && b <= 162) || (b >= 182 && b <= 192) || found_du != 0) {
            float sf_or = u2f(f2u(sf0) + (uint32_t)found_du);
            double sdb_or = 20.0 * log10((double)sf_or / (double)(1.0f + 1e-6f));
            double D_or = 2.0 * sdb_or - 30.0;
            printf("blk %3d: rf=%.4e rb=%.4e d_d=%10.5f | Df=%10.6f (%08x) Dd=%10.6f D_or=%10.6f | sf0=%08x sf_or=%08x du=%+d\n",
                   b, rf, rb, d_d, Df, f2u(Df), Dd, D_or, f2u(sf0), f2u(sf_or), found_du);
        }
    }
    return 0;
}
