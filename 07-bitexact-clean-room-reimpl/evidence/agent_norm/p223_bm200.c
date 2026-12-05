
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline double bs3d(double u){double a=fabs(u);if(a<1.0)return 2.0/3.0-a*a+0.5*a*a*a;if(a<2.0){double t=2.0-a;return t*t*t/6.0;}return 0.0;}
static inline double pwld(double L){if(L<=-29.0)return 8.0;if(L<=-12.0)return -(8.0/17.0)*(L+12.0);return -(2.0/12.0)*(L+12.0);}
static double eval_bsd(double L){int k0=(int)floor((L+12.0)/5.5);double v=0.0;for(int k=k0-1;k<=k0+2;k++){double Lk=-12.0+5.5*(double)k;v+=pwld(Lk)*bs3d((L-Lk)/5.5);}return v;}

static inline float bs3f(float u){float a=fabsf(u);if(a<1.0f)return (2.0f/3.0f)-a*a+0.5f*a*a*a;if(a<2.0f){float t=2.0f-a;return (t*t*t)/6.0f;}return 0.0f;}
static inline float pwlf(float L){if(L<=-29.0f)return 8.0f;if(L<=-12.0f)return -(8.0f/17.0f)*(L+12.0f);return -(2.0f/12.0f)*(L+12.0f);}
static float eval_bsf(float L){int k0=(int)floorf((L+12.0f)/5.5f);float v=0.0f;for(int k=k0-1;k<=k0+2;k++){float Lk=-12.0f+5.5f*(float)k;v+=pwlf(Lk)*bs3f((L-Lk)/5.5f);}return v;}

void run_dc_biquadm(float L, float dc, size_t n_frames, size_t bs, int mode, float *out2) {
    /* mode 0: vDSP_biquadm f32 coeffs, double eval_bs + pow
     * mode 1: vDSP_biquadm f64 coeffs, double eval_bs + pow
     * mode 2: vDSP_biquadm f32 coeffs, float eval_bs + powf
     * mode 3: vDSP_biquadm f32 coeffs, float eval_bs + expf(ln10/20 * gdb)
     * mode 4: vDSP_biquad f32 coeffs, double eval_bs + pow
     */
    const double sr = 48000.0;
    double k200 = tan(M_PI * 200.0 / sr);
    double b0d = k200 / (1.0 + k200), a1d = (k200 - 1.0) / (1.0 + k200);
    float b0f = (float)b0d, a1f = (float)a1d;
    double c[5];
    if (mode == 1) { c[0]=b0d; c[1]=b0d; c[2]=0; c[3]=a1d; c[4]=0; }
    else           { c[0]=b0f; c[1]=b0f; c[2]=0; c[3]=a1f; c[4]=0; }

    float u;
    if (mode == 2) u = powf(10.0f, eval_bsf(L) / 20.0f);
    else if (mode == 3) u = expf(eval_bsf(L) * (float)(M_LN10 / 20.0));
    else u = (float)pow(10.0, eval_bsd((double)L) / 20.0);

    vDSP_biquadm_Setup bm = vDSP_biquadm_CreateSetup(c, 1, 1);
    vDSP_biquad_Setup bq = vDSP_biquad_CreateSetup(c, 1);
    float bq_del[4] = { u * (1.0f - b0f), 0.0f, 0.0f, 0.0f };
    /* Pre-charge vDSP_biquadm to steady state u by running 2048 samples of constant u */
    float pre_in[512], pre_out[512];
    for (int i=0;i<512;i++) pre_in[i] = u;
    const float *pi[1] = { pre_in }; float *po[1] = { pre_out };
    for (int r=0;r<16;r++) vDSP_biquadm(bm, pi, 1, po, 1, 512);

    float dbuf[2*144]; memset(dbuf, 0, sizeof(dbuf)); size_t dpos = 0;
    float ubuf[512], gbuf[512];
    for (size_t pos=0; pos<n_frames; pos+=bs) {
        size_t n = (pos+bs<=n_frames)?bs:(n_frames-pos);
        for (size_t i=0;i<n;i++) ubuf[i] = u;
        if (mode == 4) {
            vDSP_biquad(bq, bq_del, ubuf, 1, gbuf, 1, n);
        } else {
            const float *in1[1] = { ubuf }; float *out1[1] = { gbuf };
            vDSP_biquadm(bm, in1, 1, out1, 1, n);
        }
        for (size_t i=0;i<n;i++) {
            size_t base = dpos*2;
            float dl = dbuf[base], dr = dbuf[base+1];
            dbuf[base] = dc; dbuf[base+1] = dc;
            dpos++; if (dpos == 144) dpos = 0;
            out2[2*(pos+i)] = dl * gbuf[i];
            out2[2*(pos+i)+1] = dr * gbuf[i];
        }
    }
    vDSP_biquadm_DestroySetup(bm);
    vDSP_biquad_DestroySetup(bq);
}
