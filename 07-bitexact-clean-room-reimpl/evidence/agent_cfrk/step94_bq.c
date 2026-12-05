
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <Accelerate/Accelerate.h>

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} LsmBq;

static void lsm_init(LsmBq *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0 = b0; q->b1 = b1; q->b2 = b2; q->a1 = a1; q->a2 = a2;
    double db0 = (double)b0, db1 = (double)b1, db2 = (double)b2;
    double da1 = (double)a1, da2 = (double)a2;
    double h[8], c1[8], c2[8];
    for (int k = 0; k < 8; k++) {
        if (k == 0) { h[k] = db0; c1[k] = 1.0; c2[k] = 0.0; }
        else if (k == 1) { h[k] = db1 - da1 * h[0]; c1[k] = -da1; c2[k] = 1.0; }
        else {
            h[k]  = (k == 2 ? db2 : 0.0) - da1 * h[k-1] - da2 * h[k-2];
            c1[k] = -da1 * c1[k-1] - da2 * c1[k-2];
            c2[k] = -da1 * c2[k-1] - da2 * c2[k-2];
        }
        q->H[k] = (float)h[k]; q->C1[k] = (float)c1[k]; q->C2[k] = (float)c2[k];
    }
    q->z1 = 0.0f; q->z2 = 0.0f;
}

static void lsm_proc(LsmBq *q, const float *in, float *out, size_t n) {
    float z1 = q->z1, z2 = q->z2;
    const float *H = q->H, *C1 = q->C1, *C2 = q->C2;
    const float b0 = q->b0, b1 = q->b1, b2 = q->b2, a1 = q->a1, a2 = q->a2;
    size_t i = 0;
    if (n >= 8) {
        for (; i + 8 <= n; i += 8) {
            float x0 = in[i+0], x1 = in[i+1], x2 = in[i+2], x3 = in[i+3];
            float x4 = in[i+4], x5 = in[i+5], x6 = in[i+6], x7 = in[i+7];
            float y0 = fmaf(C2[0], z2, fmaf(C1[0], z1, H[0]*x0));
            float y1 = fmaf(C2[1], z2, fmaf(C1[1], z1, fmaf(H[0], x1, H[1]*x0)));
            float y2 = fmaf(C2[2], z2, fmaf(C1[2], z1, fmaf(H[0], x2, fmaf(H[1], x1, H[2]*x0))));
            float y3 = fmaf(C2[3], z2, fmaf(C1[3], z1, fmaf(H[0], x3, fmaf(H[1], x2, fmaf(H[2], x1, H[3]*x0)))));
            float A4 = fmaf(C1[4], z1, fmaf(H[1], x3, fmaf(H[2], x2, fmaf(H[3], x1, H[4]*x0))));
            float B4 = fmaf(C2[4], z2, H[0]*x4);
            float y4 = A4 + B4;
            float A5 = fmaf(C1[5], z1, fmaf(H[2], x3, fmaf(H[3], x2, fmaf(H[4], x1, H[5]*x0))));
            float B5 = fmaf(H[0], x5, fmaf(C2[5], z2, H[1]*x4));
            float y5 = A5 + B5;
            float A6 = fmaf(C1[6], z1, fmaf(H[3], x3, fmaf(H[4], x2, fmaf(H[5], x1, H[6]*x0))));
            float B6 = fmaf(H[0], x6, fmaf(H[1], x5, fmaf(C2[6], z2, H[2]*x4)));
            float y6 = A6 + B6;
            float A7 = fmaf(C1[7], z1, fmaf(H[4], x3, fmaf(H[5], x2, fmaf(H[6], x1, H[7]*x0))));
            float B7 = fmaf(H[0], x7, fmaf(H[1], x6, fmaf(H[2], x5, fmaf(C2[7], z2, H[3]*x4))));
            float y7 = A7 + B7;
            out[i+0]=y0; out[i+1]=y1; out[i+2]=y2; out[i+3]=y3;
            out[i+4]=y4; out[i+5]=y5; out[i+6]=y6; out[i+7]=y7;
            z1 = fmaf(-a1, y7, fmaf(-a2, y6, fmaf(b1, x7, b2*x6)));
            z2 = fmaf(-a2, y7, b2*x7);
        }
    }
    for (; i < n; i++) {
        float x = in[i];
        float y = fmaf(b0, x, z1);
        z1 = fmaf(-a1, y, fmaf(b1, x, z2));
        z2 = fmaf(b2, x, -a2 * y);
        out[i] = y;
    }
    q->z1 = z1; q->z2 = z2;
}

void run_filter(int mode, const double *secs, int nsec, const float *in, float *out, size_t n) {
    memcpy(out, in, n * sizeof(float));
    if (mode == 0) { // vDSP_biquad
        vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(secs, (vDSP_Length)nsec);
        float delay[16] = {0};
        vDSP_biquad(s, delay, in, 1, out, 1, (vDSP_Length)n);
        vDSP_biquad_DestroySetup(s);
    } else if (mode == 1) { // vDSP_biquadD
        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(secs, (vDSP_Length)nsec);
        double *di = (double*)malloc(n*sizeof(double));
        double *do_ = (double*)malloc(n*sizeof(double));
        for (size_t i=0;i<n;i++) di[i] = (double)in[i];
        double delay[16] = {0};
        vDSP_biquadD(s, delay, di, 1, do_, 1, (vDSP_Length)n);
        for (size_t i=0;i<n;i++) out[i] = (float)do_[i];
        free(di); free(do_);
        vDSP_biquad_DestroySetupD(s);
    } else if (mode == 2) { // 3-tier LsmBiquad
        for (int s = 0; s < nsec; s++) {
            LsmBq q;
            lsm_init(&q, (float)secs[s*5+0], (float)secs[s*5+1], (float)secs[s*5+2], (float)secs[s*5+3], (float)secs[s*5+4]);
            lsm_proc(&q, out, out, n);
        }
    } else if (mode == 3) { // scalar TDF-II f32 FMA
        for (int s = 0; s < nsec; s++) {
            float b0=secs[s*5+0], b1=secs[s*5+1], b2=secs[s*5+2], a1=secs[s*5+3], a2=secs[s*5+4];
            float z1=0, z2=0;
            for (size_t i=0;i<n;i++) {
                float x=out[i];
                float y=fmaf(b0,x,z1);
                z1=fmaf(-a1,y,fmaf(b1,x,z2));
                z2=fmaf(b2,x,-a2*y);
                out[i]=y;
            }
        }
    } else if (mode == 4) { // DF-I f32 FMA
        for (int s = 0; s < nsec; s++) {
            float b0=secs[s*5+0], b1=secs[s*5+1], b2=secs[s*5+2], a1=secs[s*5+3], a2=secs[s*5+4];
            float x1=0, x2=0, y1=0, y2=0;
            for (size_t i=0;i<n;i++) {
                float x=out[i];
                float y=fmaf(b0,x,fmaf(b1,x1,fmaf(b2,x2,fmaf(-a1,y1,-a2*y2))));
                x2=x1; x1=x; y2=y1; y1=y;
                out[i]=y;
            }
        }
    } else if (mode == 5) { // DF-II f32 FMA
        for (int s = 0; s < nsec; s++) {
            float b0=secs[s*5+0], b1=secs[s*5+1], b2=secs[s*5+2], a1=secs[s*5+3], a2=secs[s*5+4];
            float w1=0, w2=0;
            for (size_t i=0;i<n;i++) {
                float x=out[i];
                float w=fmaf(-a1,w1,fmaf(-a2,w2,x));
                float y=fmaf(b0,w,fmaf(b1,w1,b2*w2));
                w2=w1; w1=w;
                out[i]=y;
            }
        }
    } else if (mode == 6) { // TDF-II f64 state, f32 coeffs
        for (int s = 0; s < nsec; s++) {
            double b0=(float)secs[s*5+0], b1=(float)secs[s*5+1], b2=(float)secs[s*5+2], a1=(float)secs[s*5+3], a2=(float)secs[s*5+4];
            double z1=0, z2=0;
            for (size_t i=0;i<n;i++) {
                double x=(double)out[i];
                double y=b0*x+z1;
                z1=b1*x-a1*y+z2;
                z2=b2*x-a2*y;
                out[i]=(float)y;
            }
        }
    }
}
