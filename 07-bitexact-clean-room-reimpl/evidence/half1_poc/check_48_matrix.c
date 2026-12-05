#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    FILE *f4 = fopen("lsm_imp_bs4.f32", "rb");
    float h4[672]; fread(h4, sizeof(float), 672, f4); fclose(f4);
    FILE *f8 = fopen("lsm_imp_bs8.f32", "rb");
    float h8[672]; fread(h8, sizeof(float), 672, f8); fclose(f8);

    double Rdc=4.211227893829346, Bl=0.7775164842605591, Mms=0.7559999823570251e-3, Rms=0.8043289184570312, Kms=8109.3486328125;
    double w0=sqrt(Kms/Mms), f0=w0/(2*M_PI), Q0=sqrt(Kms*Mms)/(Rms+Bl*Bl/Rdc);
    double fp_=f0*pow(10.0, -1.2000000476837158/40.0), wp=2*M_PI*fp_, Qp=1.399999976158142;
    double K=96000.0, K2=K*K, A0=K2+(wp/Qp)*K+wp*wp;
    double b0d=(K2+(w0/Q0)*K+w0*w0)/A0, b1d=2*(w0*w0-K2)/A0, b2d=(K2-(w0/Q0)*K+w0*w0)/A0;
    double a1d=2*(wp*wp-K2)/A0, a2d=(K2-(wp/Qp)*K+wp*wp)/A0;

    float b0=(float)b0d, b1=(float)b1d, b2=(float)b2d, a1=(float)a1d, a2=(float)a2d;

    // 1. Exact double impulse response from DOUBLE coeffs
    double hd[16]={0};
    {
        double z1=0, z2=0;
        for (int i=0;i<16;i++) {
            double x = (i==0)?1.0:0.0;
            double out = b0d*x + z1;
            z1 = b1d*x - a1d*out + z2;
            z2 = b2d*x - a2d*out;
            hd[i] = out;
        }
    }
    // 2. Exact double impulse response from F32-quantized coeffs
    double hf[16]={0};
    {
        double z1=0, z2=0;
        for (int i=0;i<16;i++) {
            double x = (i==0)?1.0:0.0;
            double out = (double)b0*x + z1;
            z1 = (double)b1*x - (double)a1*out + z2;
            z2 = (double)b2*x - (double)a2*out;
            hf[i] = out;
        }
    }
    // 3. Exact f32 TDF-II with fma(-a2,out,b2*x) (our c1!)
    float h_tdf_c1[16]={0};
    {
        float z1=0, z2=0;
        for (int i=0;i<16;i++) {
            float x = (i==0)?1.0f:0.0f;
            float out = fmaf(b0, x, z1);
            z1 = fmaf(-a1, out, fmaf(b1, x, z2));
            z2 = fmaf(-a2, out, b2*x);
            h_tdf_c1[i] = out;
        }
    }

    printf("n  | h4 (Apple) | h8 (Apple) | f32(hd_dbl)    | f32(hf_f32c)   | h_tdf_c1\n");
    for (int i=0;i<8;i++) {
        printf("%2d | %08x   | %08x   | %08x (%+3d) | %08x (%+3d) | %08x (%+3d)\n",
               i, bits(h4[i]), bits(h8[i]),
               bits((float)hd[i]), (int)(bits((float)hd[i])-bits(h8[i])),
               bits((float)hf[i]), (int)(bits((float)hf[i])-bits(h8[i])),
               bits(h_tdf_c1[i]), (int)(bits(h_tdf_c1[i])-bits(h8[i])));
    }

    // Now test 4-wide state response C1, C2 for n=4..15 on h4!
    // Try C1, C2 computed in double from f32 coeffs AND from double coeffs AND in float32!
    double C1d[8], C2d[8], C1f[8], C2f[8];
    C1d[0]=1; C1d[1]=-a1d; C2d[0]=0; C2d[1]=1;
    C1f[0]=1; C1f[1]=-(double)a1; C2f[0]=0; C2f[1]=1;
    for (int i=2;i<8;i++) {
        C1d[i] = -a1d*C1d[i-1] - a2d*C1d[i-2];
        C2d[i] = -a1d*C2d[i-1] - a2d*C2d[i-2];
        C1f[i] = -(double)a1*C1f[i-1] - (double)a2*C1f[i-2];
        C2f[i] = -(double)a1*C2f[i-1] - (double)a2*C2f[i-2];
    }
    float C1_32[8], C2_32[8];
    C1_32[0]=1; C1_32[1]=-a1; C2_32[0]=0; C2_32[1]=1;
    for (int i=2;i<8;i++) {
        C1_32[i] = fmaf(-a1, C1_32[i-1], -a2*C1_32[i-2]);
        C2_32[i] = fmaf(-a1, C2_32[i-1], -a2*C2_32[i-2]);
    }

    // Test 4-wide rollout on h4[4..671] using z1 = fmaf(-a1, y3, z2_2), z2 = -a2*y3!
    // Wait: in TDF-II with x=0:
    //   y[k] = C1[k]*z1 + C2[k]*z2  (for k=0..3)
    //   next z1 = fma(-a1, y[3], -a2*y[2])  (or C1[4]*z1 + C2[4]*z2!)
    //   next z2 = -a2*y[3]
    for (int mode = 0; mode < 6; mode++) {
        float c1[4], c2[4];
        for (int k=0;k<4;k++) {
            if (mode < 2) { c1[k]=(float)C1f[k]; c2[k]=(float)C2f[k]; }
            else if (mode < 4) { c1[k]=(float)C1d[k]; c2[k]=(float)C2d[k]; }
            else { c1[k]=C1_32[k]; c2[k]=C2_32[k]; }
        }
        float z1 = fmaf(-a1, h4[3], -a2*h4[2]);
        float z2 = -a2 * h4[3];
        int diffs = 0, first = -1;
        for (int b = 4; b < 672; b += 4) {
            float y[4];
            for (int k=0;k<4;k++) {
                if (mode % 2 == 0) y[k] = fmaf(c1[k], z1, c2[k] * z2);
                else               y[k] = fmaf(c2[k], z2, c1[k] * z1);
                if (bits(y[k]) != bits(h4[b+k])) { if (first < 0) first = b+k; diffs++; }
            }
            z1 = fmaf(-a1, y[3], -a2*y[2]);
            z2 = -a2 * y[3];
        }
        printf("4-wide state mode=%d: diffs=%3d/668 first=%d\n", mode, diffs, first);
    }

    // ALSO test DF-I style 4-wide state response from (y[-1], y[-2]):
    //   y[k] = A1[k]*y[-1] + A2[k]*y[-2]
    //   where A1[0] = -a1, A2[0] = -a2; A1[k] = C1[k+1], A2[k] = -a2*C1[k]!
    for (int mode = 0; mode < 6; mode++) {
        float A1[4], A2[4];
        for (int k=0;k<4;k++) {
            if (mode < 2) { A1[k]=(float)C1f[k+1]; A2[k]=(float)(-(double)a2*C1f[k]); }
            else if (mode < 4) { A1[k]=(float)C1d[k+1]; A2[k]=(float)(-a2d*C1d[k]); }
            else { A1[k]=C1_32[k+1]; A2[k]=-a2*C1_32[k]; }
        }
        float ym1 = h4[3], ym2 = h4[2];
        int diffs = 0, first = -1;
        for (int b = 4; b < 672; b += 4) {
            float y[4];
            for (int k=0;k<4;k++) {
                if (mode % 2 == 0) y[k] = fmaf(A1[k], ym1, A2[k] * ym2);
                else               y[k] = fmaf(A2[k], ym2, A1[k] * ym1);
                if (bits(y[k]) != bits(h4[b+k])) { if (first < 0) first = b+k; diffs++; }
            }
            ym2 = y[2]; ym1 = y[3];
        }
        printf("4-wide DFI   mode=%d: diffs=%3d/668 first=%d\n", mode, diffs, first);
    }
    return 0;
}
