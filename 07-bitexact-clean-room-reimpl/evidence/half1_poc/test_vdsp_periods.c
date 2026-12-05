#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    // Load exact Apple LSM Poff impulse
    FILE *fp = fopen("imp_lsm.f32", "rb");
    float raw[2048 * 4]; fread(raw, sizeof(float), 2048*4, fp); fclose(fp);
    float apple[1696]; for (int i=0;i<1696;i++) apple[i] = raw[(i+352)*4];

    // Double-bilinear coeffs
    double Rdc=4.211227893829346, Bl=0.7775164842605591, Mms=0.7559999823570251e-3, Rms=0.8043289184570312, Kms=8109.3486328125;
    double w0=sqrt(Kms/Mms), f0=w0/(2*M_PI), Q0=sqrt(Kms*Mms)/(Rms+Bl*Bl/Rdc);
    double fp_=f0*pow(10.0, -1.2000000476837158/40.0), wp=2*M_PI*fp_, Qp=1.399999976158142;
    double K=96000.0, K2=K*K, A0=K2+(wp/Qp)*K+wp*wp;
    double c[5] = {(K2+(w0/Q0)*K+w0*w0)/A0, 2*(w0*w0-K2)/A0, (K2-(w0/Q0)*K+w0*w0)/A0, 2*(wp*wp-K2)/A0, (K2-(wp/Qp)*K+wp*wp)/A0};
    float cf[5] = {c[0], c[1], c[2], c[3], c[4]};

    // Test 1: vDSP_biquad (sections=1) shift +4 vs +8
    // Test 2: vDSP_biquadm (1 sec, 4 ch) shift +4 vs +8 AND compare vs apple!
    {
        double cm[20]; for (int ch=0;ch<4;ch++) memcpy(cm + ch*5, c, 5*sizeof(double));
        vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(cm, 1, 4);
        float x0[2048]={0}, x1[2048]={0}, y0[2048]={0}, y1[2048]={0}, y2[2048]={0}, y3[2048]={0};
        const float *ins[4] = {x0, x1, x1, x1};
        float *outs[4] = {y0, y1, y2, y3};
        // shift 0
        x0[0] = 1.0f; vDSP_biquadm_ResetState(s);
        vDSP_biquadm(s, ins, 1, outs, 1, 2048);
        float ref0[1696]; memcpy(ref0, y0, 1696*sizeof(float));
        int d_apple = 0; double max_a = 0;
        for (int i=0;i<1696;i++) { if(bits(ref0[i])!=bits(apple[i])) d_apple++; double d=fabs(ref0[i]-apple[i]); if(d>max_a) max_a=d; }
        // shift 4 & 8
        int shs[3] = {1, 4, 8};
        printf("vDSP_biquadm(1sec,4ch): vs_apple diffs=%d/1696 max_abs=%.3e", d_apple, max_a);
        for (int si=0;si<3;si++) {
            int sh = shs[si];
            memset(x0, 0, sizeof(x0)); x0[sh] = 1.0f;
            vDSP_biquadm_ResetState(s);
            vDSP_biquadm(s, ins, 1, outs, 1, 2048);
            int d = 0; for (int i=0;i<1696-sh;i++) if(bits(ref0[i])!=bits(y0[i+sh])) d++;
            printf(" | sh+%d=%d", sh, d);
        }
        printf("\n");
        vDSP_biquadm_DestroySetup(s);
    }

    // Test 3: vDSP_biquadmD (1 sec, 4 ch, f64)
    {
        double cm[20]; for (int ch=0;ch<4;ch++) memcpy(cm + ch*5, c, 5*sizeof(double));
        vDSP_biquadm_SetupD s = vDSP_biquadm_CreateSetupD(cm, 1, 4);
        double x0[2048]={0}, x1[2048]={0}, y0[2048]={0}, y1[2048]={0}, y2[2048]={0}, y3[2048]={0};
        const double *ins[4] = {x0, x1, x1, x1};
        double *outs[4] = {y0, y1, y2, y3};
        x0[0] = 1.0; vDSP_biquadm_ResetStateD(s);
        vDSP_biquadmD(s, ins, 1, outs, 1, 2048);
        int d_apple = 0; double max_a = 0;
        for (int i=0;i<1696;i++) { if(bits((float)y0[i])!=bits(apple[i])) d_apple++; double d=fabs((float)y0[i]-apple[i]); if(d>max_a) max_a=d; }
        printf("vDSP_biquadmD(1sec,4ch): vs_apple diffs=%d/1696 max_abs=%.3e\n", d_apple, max_a);
        vDSP_biquadm_DestroySetupD(s);
    }

    // Test 4: vDSP_deq22 shift +1, +4, +8 AND vs apple!
    {
        float x[2050]={0}, y[2050]={0}, ref0[1696];
        x[2] = 1.0f;
        vDSP_deq22(x, 1, cf, y, 1, 2048);
        memcpy(ref0, y+2, 1696*sizeof(float));
        int d_apple = 0; double max_a = 0;
        for (int i=0;i<1696;i++) { if(bits(ref0[i])!=bits(apple[i])) d_apple++; double d=fabs(ref0[i]-apple[i]); if(d>max_a) max_a=d; }
        int shs[3] = {1, 4, 8};
        printf("vDSP_deq22             : vs_apple diffs=%d/1696 max_abs=%.3e", d_apple, max_a);
        for (int si=0;si<3;si++) {
            int sh = shs[si];
            memset(x, 0, sizeof(x)); memset(y, 0, sizeof(y)); x[2+sh] = 1.0f;
            vDSP_deq22(x, 1, cf, y, 1, 2048);
            int d = 0; for (int i=0;i<1696-sh;i++) if(bits(ref0[i])!=bits(y[2+i+sh])) d++;
            printf(" | sh+%d=%d", sh, d);
        }
        printf("\n");
    }

    // Test 5: vDSP_biquad with 2 sections (sec1=biquad, sec2=identity) shift +1, +4, +8!
    {
        double c2[10] = {c[0], c[1], c[2], c[3], c[4],  1, 0, 0, 0, 0};
        vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(c2, 2);
        float x[2048]={0}, y[2048]={0}, del[6]={0}, ref0[1696];
        x[0] = 1.0f;
        vDSP_biquad(s, del, x, 1, y, 1, 2048);
        memcpy(ref0, y, 1696*sizeof(float));
        int d_apple = 0; double max_a = 0;
        for (int i=0;i<1696;i++) { if(bits(ref0[i])!=bits(apple[i])) d_apple++; double d=fabs(ref0[i]-apple[i]); if(d>max_a) max_a=d; }
        int shs[3] = {1, 4, 8};
        printf("vDSP_biquad(2sec)      : vs_apple diffs=%d/1696 max_abs=%.3e", d_apple, max_a);
        for (int si=0;si<3;si++) {
            int sh = shs[si];
            memset(x, 0, sizeof(x)); memset(del, 0, sizeof(del)); x[sh] = 1.0f;
            vDSP_biquad(s, del, x, 1, y, 1, 2048);
            int d = 0; for (int i=0;i<1696-sh;i++) if(bits(ref0[i])!=bits(y[i+sh])) d++;
            printf(" | sh+%d=%d", sh, d);
        }
        printf("\n");
        vDSP_biquad_DestroySetup(s);
    }

    // Test 6: vDSP_biquad with 1 section (NO chunking, just full 2048) vs apple!
    {
        vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(c, 1);
        float x[2048]={0}, y[2048]={0}, del[4]={0}, ref0[1696];
        x[0] = 1.0f;
        vDSP_biquad(s, del, x, 1, y, 1, 2048);
        memcpy(ref0, y, 1696*sizeof(float));
        int d_apple = 0; double max_a = 0;
        for (int i=0;i<1696;i++) { if(bits(ref0[i])!=bits(apple[i])) d_apple++; double d=fabs(ref0[i]-apple[i]); if(d>max_a) max_a=d; }
        printf("vDSP_biquad(1sec)      : vs_apple diffs=%d/1696 max_abs=%.3e\n", d_apple, max_a);
        vDSP_biquad_DestroySetup(s);
    }
    return 0;
}
