#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}
static float step(float x, int d) {
    while (d > 0) { x = nextafterf(x, 1e30f); d--; }
    while (d < 0) { x = nextafterf(x, -1e30f); d++; }
    return x;
}

static int test_4ch(const double *secs, int nsec, const float *ref) {
    double c4[16 * 20];
    for (int s = 0; s < nsec; s++)
        for (int ch = 0; ch < 4; ch++) {
            int base = s*20 + ch*5;
            if (ch == 2) for (int j=0;j<5;j++) c4[base+j] = secs[s*5+j];
            else { c4[base]=1.0; for (int j=1;j<5;j++) c4[base+j]=0.0; }
        }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)nsec, 4);
    float in0[512]={0}, in2[512]={0}, out0[512], out2[512];
    in2[0] = 1.0f;
    const float *ins[4] = {in0, in0, in2, in0};
    float *outs[4] = {out0, out0, out2, out0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
    int d = 0;
    for (int i = 0; i < 512; i++) if (ulpd(out2[i], ref[i])) d++;
    return d;
}

/* Also check if bqm_4ch with nsec=1 is REALLY TDF2_fma! */
static int test_bqm_vs_tdf2(const double sec[5]) {
    double c4[20];
    for (int ch=0;ch<4;ch++) {
        if (ch==2) for (int j=0;j<5;j++) c4[ch*5+j]=sec[j];
        else { c4[ch*5]=1.0; for (int j=1;j<5;j++) c4[ch*5+j]=0.0; }
    }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, 1, 4);
    float in0[512]={0}, in2[512]={0}, o0[512], o2[512]; in2[0]=1.0f;
    const float *ins[4]={in0,in0,in2,in0}; float *outs[4]={o0,o0,o2,o0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);

    float cf[5] = {(float)sec[0],(float)sec[1],(float)sec[2],(float)sec[3],(float)sec[4]};
    float z1=0,z2=0, tdf[512];
    for (int i=0;i<512;i++) {
        float x=(i==0)?1.0f:0.0f;
        float y = fmaf(cf[0], x, z1);
        z1 = fmaf(-cf[3], y, fmaf(cf[1], x, z2));
        z2 = fmaf(-cf[4], y, cf[2]*x);
        tdf[i] = y;
    }
    int d=0; for (int i=0;i<512;i++) if (ulpd(o2[i], tdf[i])) d++;
    return d;
}

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char path[256];
    float ref[512];
    const double PId = 3.14159265358979323846;

    /* 1. Test N2_6dB with 2-sec: [G,0,0,0,0] + [norm_bq], [b0,0,0,0,0] + [1,b1/b0,...], and reversed, WITH ±2 ULP search! */
    snprintf(path, sizeof(path), "%s/shelf32k_N2_6dB.f32", S);
    FILE *f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);

    double wc = tan(PId * sqrt(6000.0 * 3000.0) / 48000.0);
    double G = pow(10.0, 6.0 / 20.0), gp = pow(G, 0.25), c = sqrt(2.0);
    double wz = wc / gp, wp = wc * gp, dp = 1.0 + c*wp + wp*wp;
    double nb0 = (1.0 + c*wz + wz*wz)/dp;
    double nb1 = 2.0*(wz*wz - 1.0)/dp;
    double nb2 = (1.0 - c*wz + wz*wz)/dp;
    double a1 = 2.0*(wp*wp - 1.0)/dp;
    double a2 = (1.0 - c*wp + wp*wp)/dp;
    double s1test[5] = {G*nb0, G*nb1, G*nb2, a1, a2};
    printf("bqm_4ch(1-sec) vs TDF2_fma diffs = %d/512\n", test_bqm_vs_tdf2(s1test));

    /* Search 2-sec: [G,0,0,0,0] + [nb0,nb1,nb2,a1,a2] */
    float Gf = (float)G, nf[5] = {(float)nb0, (float)nb1, (float)nb2, (float)a1, (float)a2};
    for (int order = 0; order < 2; order++) {
        int best = 999; float bG=0, bc[5]={0};
        for (int dg=-1;dg<=1;dg++)
        for (int d0=-2;d0<=2;d0++)
        for (int d1=-2;d1<=2;d1++)
        for (int d2=-2;d2<=2;d2++)
        for (int d3=-1;d3<=1;d3++)
        for (int d4=-1;d4<=1;d4++) {
            double s2[10];
            if (order == 0) {
                s2[0]=step(Gf,dg); s2[1]=0; s2[2]=0; s2[3]=0; s2[4]=0;
                s2[5]=step(nf[0],d0); s2[6]=step(nf[1],d1); s2[7]=step(nf[2],d2); s2[8]=step(nf[3],d3); s2[9]=step(nf[4],d4);
            } else {
                s2[0]=step(nf[0],d0); s2[1]=step(nf[1],d1); s2[2]=step(nf[2],d2); s2[3]=step(nf[3],d3); s2[4]=step(nf[4],d4);
                s2[5]=step(Gf,dg); s2[6]=0; s2[7]=0; s2[8]=0; s2[9]=0;
            }
            int df = test_4ch(s2, 2, ref);
            if (df < best) { best = df; bG = step(Gf,dg); for(int j=0;j<5;j++) bc[j]=(float)(order==0?s2[5+j]:s2[j]); }
        }
        printf("N2_6dB 2-sec G-sep (order=%d): best=%d/512  G_ulp=%d bq_ulps=(%d,%d,%d,%d,%d)\n",
               order, best, ulpd(bG,Gf), ulpd(bc[0],nf[0]), ulpd(bc[1],nf[1]), ulpd(bc[2],nf[2]), ulpd(bc[3],nf[3]), ulpd(bc[4],nf[4]));
    }

    /* 2. Test N1_orig with 2-sec: [G,0,0,0,0] + [1st-order] AND [b0,0,0,0,0] + [1, b1/b0, 0, a1, 0]! */
    snprintf(path, sizeof(path), "%s/shelf32k_N1_orig.f32", S);
    f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
    double f0 = 1539.9212646484375, f1 = 1026.6142578125, g = 1.3668289184570312;
    wc = tan(PId * sqrt(f0 * f1) / 48000.0);
    G = pow(10.0, g / 20.0); double A = sqrt(G);
    dp = 1.0 + wc*A;
    float G1 = (float)G, n1[3] = {(float)((1.0+wc/A)/dp), (float)((wc/A-1.0)/dp), (float)((wc*A-1.0)/dp)};
    for (int order = 0; order < 2; order++) {
        int best = 999; int bd[4]={0};
        for (int dg=-2;dg<=2;dg++)
        for (int d0=-3;d0<=3;d0++)
        for (int d1=-3;d1<=3;d1++)
        for (int da=-3;da<=3;da++) {
            double s2[10];
            if (order == 0) {
                s2[0]=step(G1,dg); s2[1]=0; s2[2]=0; s2[3]=0; s2[4]=0;
                s2[5]=step(n1[0],d0); s2[6]=step(n1[1],d1); s2[7]=0; s2[8]=step(n1[2],da); s2[9]=0;
            } else {
                s2[0]=step(n1[0],d0); s2[1]=step(n1[1],d1); s2[2]=0; s2[3]=step(n1[2],da); s2[4]=0;
                s2[5]=step(G1,dg); s2[6]=0; s2[7]=0; s2[8]=0; s2[9]=0;
            }
            int df = test_4ch(s2, 2, ref);
            if (df < best) { best = df; bd[0]=dg; bd[1]=d0; bd[2]=d1; bd[3]=da; }
        }
        printf("N1_orig 2-sec G-sep (order=%d): best=%d/512  ulps=(%d,%d,%d,%d)\n", order, best, bd[0], bd[1], bd[2], bd[3]);
    }
    return 0;
}
