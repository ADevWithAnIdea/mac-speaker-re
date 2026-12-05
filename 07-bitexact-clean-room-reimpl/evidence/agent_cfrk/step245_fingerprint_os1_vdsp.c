#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
};

/* Test ALL polyphase vDSP_conv variants:
 *  - IF_sign: -1 or +1 (pre-reversed)
 *  - Pe in {25, 26, 28, 32}, Po in {24, 25, 26, 28, 32}
 *  - stride_mode: 0 (planar 1x buffers), 1 (interleaved 2x buffer with IC=2 / IA=2), 2 (full 49-tap on 2x zero-stuffed? no bs=4==8 ruled that out, check anyway!)
 *  - gain_mode: 0 (2*he in up, he in dn), 1 (he in up, 2*he in dn), 2 (sqrt(2) in both)
 */
static void run_variant(int IF_sign, int Pe, int Po, int lz_e, int lz_o, int stride_mode, int gain_mode,
                        const float *x, int N, int bs, float *y) {
    float hf[49];
    for (int k=0;k<49;k++) hf[k] = (float)OS1_HALF[abs(k-24)];
    float he_u[36]={0}, ho_u[36]={0}, he_d[36]={0}, ho_d[36]={0};
    float gu = (gain_mode==0) ? 2.0f : ((gain_mode==1) ? 1.0f : 1.41421356f);
    float gd = (gain_mode==0) ? 1.0f : ((gain_mode==1) ? 2.0f : 1.41421356f);
    for (int j=0;j<25;j++) { he_u[lz_e+j] = gu*hf[2*j]; he_d[lz_e+j] = gd*hf[2*j]; }
    for (int j=0;j<24;j++) { ho_u[lz_o+j] = gu*hf[2*j+1]; ho_d[lz_o+j] = gd*hf[2*j+1]; }

    float he_u_r[36], ho_u_r[36], he_d_r[36], ho_d_r[36];
    for (int j=0;j<Pe;j++) { he_u_r[j]=he_u[Pe-1-j]; he_d_r[j]=he_d[Pe-1-j]; }
    for (int j=0;j<Po;j++) { ho_u_r[j]=ho_u[Po-1-j]; ho_d_r[j]=ho_d[Po-1-j]; }

    float sf = 1.0f + 1e-6f, inv_sf = 1.0f / sf;
    float h1[40]={0}, heh[40]={0}, hoh[40]={0};
    int He = Pe - 1, Ho = Po - 1;
    int Hmax = (He > Ho ? He : Ho) + 2;

    for (int pos=0; pos<N; pos+=bs) {
        int n = (pos+bs<=N)?bs:(N-pos);
        float pad1[600]={0}, pade[600]={0}, pado[600]={0};
        float ze[512], zo[512], ye[512], yo[512];
        float z2[1200]={0};
        memcpy(pad1, h1, (size_t)Hmax*4);
        for (int i=0;i<n;i++) pad1[Hmax+i] = x[pos+i]*sf;
        memcpy(h1, pad1+n, (size_t)Hmax*4);

        const float *pa_e = pad1 + (Hmax - He) + lz_e;
        const float *pa_o = pad1 + (Hmax - Ho) + lz_o;
        if (stride_mode == 0) {
            if (IF_sign < 0) {
                vDSP_conv(pa_e, 1, he_u + Pe - 1, -1, ze, 1, n, Pe);
                vDSP_conv(pa_o, 1, ho_u + Po - 1, -1, zo, 1, n, Po);
            } else {
                vDSP_conv(pa_e, 1, he_u_r, 1, ze, 1, n, Pe);
                vDSP_conv(pa_o, 1, ho_u_r, 1, zo, 1, n, Po);
            }
            memcpy(pade, heh, (size_t)Hmax*4); memcpy(pade+Hmax, ze, (size_t)n*4); memcpy(heh, pade+n, (size_t)Hmax*4);
            memcpy(pado, hoh, (size_t)Hmax*4); memcpy(pado+Hmax, zo, (size_t)n*4); memcpy(hoh, pado+n, (size_t)Hmax*4);
            const float *pe_d = pade + (Hmax - He) + lz_e;
            const float *po_d = pado + (Hmax - Ho) + lz_o - 1;
            if (IF_sign < 0) {
                vDSP_conv(pe_d, 1, he_d + Pe - 1, -1, ye, 1, n, Pe);
                vDSP_conv(po_d, 1, ho_d + Po - 1, -1, yo, 1, n, Po);
            } else {
                vDSP_conv(pe_d, 1, he_d_r, 1, ye, 1, n, Pe);
                vDSP_conv(po_d, 1, ho_d_r, 1, yo, 1, n, Po);
            }
        } else {
            /* stride_mode == 1: upsample writes into interleaved z2 with IC=2, downsample reads IA=2! */
            for (int i=0;i<Hmax;i++) { z2[2*i]=heh[i]; z2[2*i+1]=hoh[i]; }
            if (IF_sign < 0) {
                vDSP_conv(pa_e, 1, he_u + Pe - 1, -1, z2 + 2*Hmax,     2, n, Pe);
                vDSP_conv(pa_o, 1, ho_u + Po - 1, -1, z2 + 2*Hmax + 1, 2, n, Po);
            } else {
                vDSP_conv(pa_e, 1, he_u_r, 1, z2 + 2*Hmax,     2, n, Pe);
                vDSP_conv(pa_o, 1, ho_u_r, 1, z2 + 2*Hmax + 1, 2, n, Po);
            }
            for (int i=0;i<Hmax;i++) { heh[i]=z2[2*(n+i)]; hoh[i]=z2[2*(n+i)+1]; }
            const float *pe_d = z2 + 2*((Hmax - He) + lz_e);
            const float *po_d = z2 + 2*((Hmax - Ho) + lz_o - 1) + 1;
            if (IF_sign < 0) {
                vDSP_conv(pe_d, 2, he_d + Pe - 1, -1, ye, 1, n, Pe);
                vDSP_conv(po_d, 2, ho_d + Po - 1, -1, yo, 1, n, Po);
            } else {
                vDSP_conv(pe_d, 2, he_d_r, 1, ye, 1, n, Pe);
                vDSP_conv(po_d, 2, ho_d_r, 1, yo, 1, n, Po);
            }
        }
        for (int i=0;i<n;i++) y[pos+i] = (ye[i] + yo[i]) * inv_sf;
    }
}

int main(void) {
    FILE *f1 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_10k_bs1.f32", "rb");
    FILE *f4 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_10k_bs4.f32", "rb");
    FILE *f5 = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/os1_10k_bs512.f32", "rb");
    float o1[512], o4[512], o5[512];
    fread(o1, 4, 512, f1); fread(o4, 4, 512, f4); fread(o5, 4, 512, f5);
    fclose(f1); fclose(f4); fclose(f5);
    float x[512];
    for (int i=0;i<512;i++) x[i] = (float)(0.25 * sin(2.0*M_PI*10000.0*i/48000.0));
    printf("Oracle zeros: o1[48]=0x%08x o4[48]=0x%08x o5[48]=0x%08x | o5[60]=0x%08x o5[72]=0x%08x\n",
           f2u(o1[48]), f2u(o4[48]), f2u(o5[48]), f2u(o5[60]), f2u(o5[72]));

    int Pes[] = {25, 26, 28, 32};
    int Pos[] = {24, 25, 26, 28, 32};
    for (int sm=0; sm<2; sm++)
    for (int ifs=-1; ifs<=1; ifs+=2)
    for (int gm=0; gm<3; gm++)
    for (int ie=0; ie<4; ie++)
    for (int io=0; io<5; io++) {
        int Pe=Pes[ie], Po=Pos[io];
        for (int lze=0; lze<=1 && lze<=Pe-25; lze++)
        for (int lzo=0; lzo<=1 && lzo<=Po-24; lzo++) {
            float y1[512], y4[512], y5[512];
            run_variant(ifs, Pe, Po, lze, lzo, sm, gm, x, 512, 1, y1);
            run_variant(ifs, Pe, Po, lze, lzo, sm, gm, x, 512, 4, y4);
            run_variant(ifs, Pe, Po, lze, lzo, sm, gm, x, 512, 512, y5);
            double c15=0, x15=0, y15=0, c14=0, x14=0, y14=0;
            int ex1=0, ex5=0;
            for (int i=48;i<512;i++) {
                double dm5=(double)y5[i]-(double)y1[i], do5=(double)o5[i]-(double)o1[i];
                double dm4=(double)y4[i]-(double)y1[i], do4=(double)o4[i]-(double)o1[i];
                c15+=dm5*do5; x15+=dm5*dm5; y15+=do5*do5;
                c14+=dm4*do4; x14+=dm4*dm4; y14+=do4*do4;
                if (f2u(y1[i])==f2u(o1[i])) ex1++;
                if (f2u(y5[i])==f2u(o5[i])) ex5++;
            }
            double r15 = c15 / sqrt((x15+1e-30)*(y15+1e-30));
            double r14 = c14 / sqrt((x14+1e-30)*(y14+1e-30));
            if (fabs(r15) > 0.35 || fabs(r14) > 0.35 || ex5 > 120) {
                printf("sm=%d IF=%+d gm=%d Pe=%2d Po=%2d lz=(%d,%d) | r15=%+.4f r14=%+.4f | ex1=%3d ex5=%3d | y5[48]=0x%08x y5[60]=0x%08x\n",
                       sm, ifs, gm, Pe, Po, lze, lzo, r15, r14, ex1, ex5, f2u(y5[48]), f2u(y5[60]));
            }
        }
    }
    printf("Done.\n");
    return 0;
}
