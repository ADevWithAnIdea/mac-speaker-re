
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

void run_de_with_S(
    int mode,
    const double *c_pre,
    const double *c_post,
    const float *in,
    float *out,
    size_t n,
    float sf,
    float inv_sf
) {
    float *mid = (float*)malloc(n * sizeof(float));
    if (mode == 0) { // TDF2 f32 FMA
        float b0=c_pre[0], b1=c_pre[1], b2=c_pre[2], a1=c_pre[3], a2=c_pre[4];
        float z1=0, z2=0;
        for (size_t i=0;i<n;i++) {
            float x=in[i]; float y=fmaf(b0,x,z1);
            z1=fmaf(-a1,y,fmaf(b1,x,z2)); z2=fmaf(b2,x,-a2*y);
            mid[i] = (y * sf) * inv_sf;
        }
        b0=c_post[0]; b1=c_post[1]; b2=c_post[2]; a1=c_post[3]; a2=c_post[4];
        z1=0; z2=0;
        for (size_t i=0;i<n;i++) {
            float x=mid[i]; float y=fmaf(b0,x,z1);
            z1=fmaf(-a1,y,fmaf(b1,x,z2)); z2=fmaf(b2,x,-a2*y);
            out[i] = y;
        }
    } else if (mode == 1) { // TDF2 f64 state, f64 coeffs
        double b0=c_pre[0], b1=c_pre[1], b2=c_pre[2], a1=c_pre[3], a2=c_pre[4];
        double z1=0, z2=0;
        for (size_t i=0;i<n;i++) {
            double x=(double)in[i]; double y=b0*x+z1;
            z1=b1*x-a1*y+z2; z2=b2*x-a2*y;
            float yf = (float)y;
            mid[i] = (yf * sf) * inv_sf;
        }
        b0=c_post[0]; b1=c_post[1]; b2=c_post[2]; a1=c_post[3]; a2=c_post[4];
        z1=0; z2=0;
        for (size_t i=0;i<n;i++) {
            double x=(double)mid[i]; double y=b0*x+z1;
            z1=b1*x-a1*y+z2; z2=b2*x-a2*y;
            out[i] = (float)y;
        }
    } else if (mode == 2) { // TDF2 f64 state, f32 coeffs
        double b0=(float)c_pre[0], b1=(float)c_pre[1], b2=(float)c_pre[2], a1=(float)c_pre[3], a2=(float)c_pre[4];
        double z1=0, z2=0;
        for (size_t i=0;i<n;i++) {
            double x=(double)in[i]; double y=b0*x+z1;
            z1=b1*x-a1*y+z2; z2=b2*x-a2*y;
            float yf = (float)y;
            mid[i] = (yf * sf) * inv_sf;
        }
        b0=(float)c_post[0]; b1=(float)c_post[1]; b2=(float)c_post[2]; a1=(float)c_post[3]; a2=(float)c_post[4];
        z1=0; z2=0;
        for (size_t i=0;i<n;i++) {
            double x=(double)mid[i]; double y=b0*x+z1;
            z1=b1*x-a1*y+z2; z2=b2*x-a2*y;
            out[i] = (float)y;
        }
    } else if (mode == 3) { // vDSP_biquadD
        double *di = (double*)malloc(n*sizeof(double));
        double *do_ = (double*)malloc(n*sizeof(double));
        vDSP_biquad_SetupD s1 = vDSP_biquad_CreateSetupD(c_pre, 1);
        vDSP_biquad_SetupD s2 = vDSP_biquad_CreateSetupD(c_post, 1);
        double d1[4]={0}, d2[4]={0};
        for (size_t i=0;i<n;i++) di[i] = (double)in[i];
        vDSP_biquadD(s1, d1, di, 1, do_, 1, n);
        for (size_t i=0;i<n;i++) { float yf = (float)do_[i]; di[i] = (double)((yf * sf) * inv_sf); }
        vDSP_biquadD(s2, d2, di, 1, do_, 1, n);
        for (size_t i=0;i<n;i++) out[i] = (float)do_[i];
        vDSP_biquad_DestroySetupD(s1); vDSP_biquad_DestroySetupD(s2);
        free(di); free(do_);
    } else if (mode == 4) { // vDSP_biquad f32
        vDSP_biquad_Setup s1 = vDSP_biquad_CreateSetup(c_pre, 1);
        vDSP_biquad_Setup s2 = vDSP_biquad_CreateSetup(c_post, 1);
        float d1[4]={0}, d2[4]={0};
        vDSP_biquad(s1, d1, in, 1, mid, 1, n);
        for (size_t i=0;i<n;i++) mid[i] = (mid[i] * sf) * inv_sf;
        vDSP_biquad(s2, d2, mid, 1, out, 1, n);
        vDSP_biquad_DestroySetup(s1); vDSP_biquad_DestroySetup(s2);
    }
    free(mid);
}
