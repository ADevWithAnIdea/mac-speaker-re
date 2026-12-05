#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void cmp(const char *name, const float *ref, const float *y, int n) {
    int diffs = 0, first = -1;
    uint32_t max_ulp = 0;
    double max_abs = 0;
    for (int i = 0; i < n; i++) {
        uint32_t a = bits(ref[i]), b = bits(y[i]);
        if (a != b) {
            if (first < 0) first = i;
            diffs++;
            double d = fabs((double)ref[i] - (double)y[i]);
            if (d > max_abs) max_abs = d;
            if ((a>>31)==(b>>31)) { uint32_t u = a>b?a-b:b-a; if (u>max_ulp) max_ulp=u; }
        }
    }
    printf("%-32s: diffs=%3d/%d first=%3d max_ulp=%6u max_abs=%.3e\n", name, diffs, n, first, max_ulp, max_abs);
}

static void run_all_realizations(const char *tag, float b0, float b1, float b2, float a1, float a2, const float *ref, int n) {
    float y[672];
    printf("\n--- %s: b=[%08x %08x %08x] a=[%08x %08x] ---\n", tag, bits(b0), bits(b1), bits(b2), bits(a1), bits(a2));
    // 1. TDF-II no-FMA
    {
        float z1=0, z2=0;
        for (int i=0;i<n;i++) {
            float x = (i==0)?1.0f:0.0f;
            float out = b0*x + z1;
            z1 = b1*x - a1*out + z2;
            z2 = b2*x - a2*out;
            y[i] = out;
        }
        cmp("TDF-II f32 (no-FMA, b-a+z)", ref, y, n);
    }
    // 2. TDF-II no-FMA alt assoc: (b1*x + z2) - a1*out
    {
        float z1=0, z2=0;
        for (int i=0;i<n;i++) {
            float x = (i==0)?1.0f:0.0f;
            float out = b0*x + z1;
            z1 = (b1*x + z2) - a1*out;
            z2 = b2*x - a2*out;
            y[i] = out;
        }
        cmp("TDF-II f32 (no-FMA, b+z-a)", ref, y, n);
    }
    // 3. TDF-II FMA: out=fma(b0,x,z1); z1=fma(-a1,out,fma(b1,x,z2)); z2=fma(-a2,out,b2*x)
    {
        float z1=0, z2=0;
        for (int i=0;i<n;i++) {
            float x = (i==0)?1.0f:0.0f;
            float out = fmaf(b0, x, z1);
            z1 = fmaf(-a1, out, fmaf(b1, x, z2));
            z2 = fmaf(-a2, out, b2*x);
            y[i] = out;
        }
        cmp("TDF-II f32 (FMA -a, b+z)", ref, y, n);
    }
    // 4. TDF-II FMA alt: z1=fma(b1,x,fma(-a1,out,z2)); z2=fma(b2,x,-a2*out)
    {
        float z1=0, z2=0;
        for (int i=0;i<n;i++) {
            float x = (i==0)?1.0f:0.0f;
            float out = fmaf(b0, x, z1);
            z1 = fmaf(b1, x, fmaf(-a1, out, z2));
            z2 = fmaf(b2, x, -a2*out);
            y[i] = out;
        }
        cmp("TDF-II f32 (FMA b, -a+z)", ref, y, n);
    }
    // 5. DF-II f32 no-FMA
    {
        float w1=0, w2=0;
        for (int i=0;i<n;i++) {
            float x = (i==0)?1.0f:0.0f;
            float w = x - a1*w1 - a2*w2;
            y[i] = b0*w + b1*w1 + b2*w2;
            w2=w1; w1=w;
        }
        cmp("DF-II f32 (no-FMA)", ref, y, n);
    }
    // 6. DF-II f32 FMA
    {
        float w1=0, w2=0;
        for (int i=0;i<n;i++) {
            float x = (i==0)?1.0f:0.0f;
            float w = fmaf(-a2, w2, fmaf(-a1, w1, x));
            y[i] = fmaf(b2, w2, fmaf(b1, w1, b0*w));
            w2=w1; w1=w;
        }
        cmp("DF-II f32 (FMA 1)", ref, y, n);
    }
    // 7. DF-I f32 no-FMA
    {
        float x1=0, x2=0, y1=0, y2=0;
        for (int i=0;i<n;i++) {
            float x = (i==0)?1.0f:0.0f;
            float out = b0*x + b1*x1 + b2*x2 - a1*y1 - a2*y2;
            x2=x1; x1=x; y2=y1; y1=out;
            y[i] = out;
        }
        cmp("DF-I f32 (no-FMA)", ref, y, n);
    }
    // 8. DF-I f32 FMA
    {
        float x1=0, x2=0, y1=0, y2=0;
        for (int i=0;i<n;i++) {
            float x = (i==0)?1.0f:0.0f;
            float out = fmaf(-a2, y2, fmaf(-a1, y1, fmaf(b2, x2, fmaf(b1, x1, b0*x))));
            x2=x1; x1=x; y2=y1; y1=out;
            y[i] = out;
        }
        cmp("DF-I f32 (FMA 1)", ref, y, n);
    }
    // 9. DF-I f32 FMA alt (y first, then x)
    {
        float x1=0, x2=0, y1=0, y2=0;
        for (int i=0;i<n;i++) {
            float x = (i==0)?1.0f:0.0f;
            float out = fmaf(b0, x, fmaf(b1, x1, fmaf(b2, x2, fmaf(-a1, y1, -a2*y2))));
            x2=x1; x1=x; y2=y1; y1=out;
            y[i] = out;
        }
        cmp("DF-I f32 (FMA 2)", ref, y, n);
    }
    // 10. DF-I f32 FMA paired: (b0*x + b1*x1 + b2*x2) + (-a1*y1 - a2*y2)
    {
        float x1=0, x2=0, y1=0, y2=0;
        for (int i=0;i<n;i++) {
            float x = (i==0)?1.0f:0.0f;
            float ff = fmaf(b2, x2, fmaf(b1, x1, b0*x));
            float fb = fmaf(-a2, y2, -a1*y1);
            float out = ff + fb;
            x2=x1; x1=x; y2=y1; y1=out;
            y[i] = out;
        }
        cmp("DF-I f32 (FMA paired)", ref, y, n);
    }
    // 11. TDF-II f64 state (f32 coeffs)
    {
        double z1=0, z2=0;
        for (int i=0;i<n;i++) {
            double x = (i==0)?1.0:0.0;
            double out = (double)b0*x + z1;
            z1 = (double)b1*x - (double)a1*out + z2;
            z2 = (double)b2*x - (double)a2*out;
            y[i] = (float)out;
        }
        cmp("TDF-II f64-state (f32-coeffs)", ref, y, n);
    }
}

int main(void) {
    FILE *fp = fopen("lsm_imp_bs1.f32", "rb");
    float ref[672]; fread(ref, sizeof(float), 672, fp); fclose(fp);

    // Double-precision bilinear coeffs
    double Rdc=4.211227893829346, Bl=0.7775164842605591, Mms=0.7559999823570251e-3, Rms=0.8043289184570312, Kms=8109.3486328125;
    double w0=sqrt(Kms/Mms), f0=w0/(2*M_PI), Q0=sqrt(Kms*Mms)/(Rms+Bl*Bl/Rdc);
    double fp_=f0*pow(10.0, -1.2000000476837158/40.0), wp=2*M_PI*fp_, Qp=1.399999976158142;
    double K=96000.0, K2=K*K;
    double A0=K2+(wp/Qp)*K+wp*wp;
    double b0d=(K2+(w0/Q0)*K+w0*w0)/A0, b1d=2*(w0*w0-K2)/A0, b2d=(K2-(w0/Q0)*K+w0*w0)/A0;
    double a1d=2*(wp*wp-K2)/A0, a2d=(K2-(wp/Qp)*K+wp*wp)/A0;

    run_all_realizations("double-bilinear -> f32", (float)b0d, (float)b1d, (float)b2d, (float)a1d, (float)a2d, ref, 672);

    // Pure f64 TDF-II
    {
        double z1=0, z2=0; float y[672];
        for (int i=0;i<672;i++) {
            double x = (i==0)?1.0:0.0;
            double out = b0d*x + z1;
            z1 = b1d*x - a1d*out + z2;
            z2 = b2d*x - a2d*out;
            y[i] = (float)out;
        }
        cmp("TDF-II pure f64 (f64-coeffs)", ref, y, 672);
    }

    // Float32-derived bilinear coeffs
    float Rdcf=4.211227893829346f, Blf=0.7775164842605591f, Mmsf=0.7559999823570251e-3f, Rmsf=0.8043289184570312f, Kmsf=8109.3486328125f;
    float w0f=sqrtf(Kmsf/Mmsf), f0f=w0f/(2*(float)M_PI), Q0f=sqrtf(Kmsf*Mmsf)/(Rmsf+Blf*Blf/Rdcf);
    float fpf=f0f*powf(10.0f, -1.2000000476837158f/40.0f), wpf=2*(float)M_PI*fpf, Qpf=1.399999976158142f;
    float Kf=96000.0f, K2f=Kf*Kf, A0f=K2f+(wpf/Qpf)*Kf+wpf*wpf;
    float b0f=(K2f+(w0f/Q0f)*Kf+w0f*w0f)/A0f, b1f=2*(w0f*w0f-K2f)/A0f, b2f=(K2f-(w0f/Q0f)*Kf+w0f*w0f)/A0f;
    float a1f=2*(wpf*wpf-K2f)/A0f, a2f=(K2f-(wpf/Qpf)*Kf+wpf*wpf)/A0f;
    run_all_realizations("float32-bilinear", b0f, b1f, b2f, a1f, a2f, ref, 672);

    // Check first 8 samples of ref vs best
    printf("\nRef h[0..7]: ");
    for (int i=0;i<8;i++) printf("%08x ", bits(ref[i]));
    printf("\n");
    return 0;
}
