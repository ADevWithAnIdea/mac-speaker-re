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

static void run_os_plz(int P, int lz_e, int lz_o, const float *x, int N, int bs, float *y) {
    float hf[49], he[36]={0}, ho[36]={0}, he2[36]={0}, ho2[36]={0}, ho_dn[36]={0};
    for (int k=0;k<49;k++) hf[k] = (float)OS1_HALF[abs(k-24)];
    for (int j=0;j<25;j++) { he[lz_e+j]=hf[2*j]; he2[lz_e+j]=2.0f*hf[2*j]; }
    for (int j=0;j<24;j++) { ho2[lz_o+j]=2.0f*hf[2*j+1]; ho_dn[lz_o+j]=hf[2*j+1]; }

    float sf = 1.0f + 1e-6f, inv_sf = 1.0f / sf;
    float h1[40]={0}, heh[40]={0}, hoh[40]={0};
    int H = P - 1;
    for (int pos = 0; pos < N; pos += bs) {
        int n = (pos + bs <= N) ? bs : (N - pos);
        float pad1[560]={0}, ze[512], zo[512], pade[560]={0}, pado[560]={0}, ye[512], yo[512];
        memcpy(pad1, h1, (size_t)H*4);
        for (int i=0;i<n;i++) pad1[H+i] = x[pos+i] * sf;
        memcpy(h1, pad1+n, (size_t)H*4);
        /* Causal alignment: out[i] = sum_j he2[lz_e+j] * x[i-j] -> needs pad1[H+i+lz_e - (lz_e+j)]! */
        vDSP_conv(pad1 + lz_e, 1, he2 + P - 1, -1, ze, 1, n, P);
        vDSP_conv(pad1 + lz_o, 1, ho2 + P - 1, -1, zo, 1, n, P);
        memcpy(pade, heh, (size_t)H*4); memcpy(pade+H, ze, (size_t)n*4); memcpy(heh, pade+n, (size_t)H*4);
        memcpy(pado, hoh, (size_t)H*4); memcpy(pado+H, zo, (size_t)n*4); memcpy(hoh, pado+n, (size_t)H*4);
        vDSP_conv(pade + lz_e, 1, he + P - 1, -1, ye, 1, n, P);
        /* odd branch delayed by 1 sample: pado + lz_o - 1 */
        vDSP_conv(pado + lz_o - 1, 1, ho_dn + P - 1, -1, yo, 1, n, P);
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

    for (int P = 25; P <= 32; P++) {
      for (int lz_e = 0; lz_e <= P - 25; lz_e++) {
        for (int lz_o = 1; lz_o <= P - 24; lz_o++) {
            float y1[512], y4[512], y5[512];
            run_os_plz(P, lz_e, lz_o, x, 512, 1, y1);
            run_os_plz(P, lz_e, lz_o, x, 512, 4, y4);
            run_os_plz(P, lz_e, lz_o, x, 512, 512, y5);
            double c15_xy=0, c15_xx=0, c15_yy=0, c14_xy=0, c14_xx=0, c14_yy=0;
            int ex1=0, ex5=0;
            for (int i=48;i<512;i++) {
                double dm5=(double)y5[i]-(double)y1[i], do5=(double)o5[i]-(double)o1[i];
                double dm4=(double)y4[i]-(double)y1[i], do4=(double)o4[i]-(double)o1[i];
                c15_xy+=dm5*do5; c15_xx+=dm5*dm5; c15_yy+=do5*do5;
                c14_xy+=dm4*do4; c14_xx+=dm4*dm4; c14_yy+=do4*do4;
                if (f2u(y1[i])==f2u(o1[i])) ex1++;
                if (f2u(y5[i])==f2u(o5[i])) ex5++;
            }
            double r15 = c15_xy / sqrt((c15_xx+1e-30)*(c15_yy+1e-30));
            double r14 = c14_xy / sqrt((c14_xx+1e-30)*(c14_yy+1e-30));
            if (r15 > 0.25 || r14 > 0.25 || ex5 > 100) {
                printf("HIT! P=%2d lze=%d lzo=%d | r15=%+.4f r14=%+.4f | ex1=%3d ex5=%3d\n",
                       P, lz_e, lz_o, r15, r14, ex1, ex5);
            }
        }
      }
    }
    printf("Done sweep.\n");
    return 0;
}
