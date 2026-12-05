#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static const float  PIf = 3.14159265358979323846f;
static const double PId = 3.14159265358979323846;

/* Exact stage08_tone3.c design_peaking (alg_ver: 0=Q*G, 1=Q*sqrt(G), 2=Q*1.0!) */
static void design_peaking_t3(float f0, float Q, float gain_db, int alg_ver, float fs, double out[5]) {
    const float LOG2Ef = 1.4426950408889634f;
    int inv = (gain_db < 0.0f);
    float g = fabsf(gain_db);
    float G = powf(10.0f, 0.05f * g);
    float A = sqrtf(G);
    float Qp = (alg_ver == 0) ? (Q * G) : (alg_ver == 1 ? (Q * A) : Q);

    float w0 = (float)(2.0 * PId * (double)f0 / (double)fs);
    float sig = w0 / (2.0f * Qp);
    float sw = sig / w0;
    float a1, a2;
    if (sw <= 1.0f) {
        a1 = -2.0f * exp2f(-sig * LOG2Ef) * cosf(w0 * sqrtf(1.0f - sw * sw));
    } else {
        a1 = -2.0f * exp2f(-sig * LOG2Ef) * coshf(w0 * sqrtf(sw * sw - 1.0f));
    }
    a2 = exp2f(-2.0f * sig * LOG2Ef);

    const float s32 = 0.8660254037844386f;
    float r1 = 1.0f + 0.5f * a1 - 0.5f * a2;
    float i1 = s32 * (a1 + a2);
    float r2 = 1.0f - 0.5f * a1 - 0.5f * a2;
    float i2 = s32 * (a1 - a2);
    float A1f = fmaf(i1, i1, r1 * r1);
    float A2f = fmaf(i2, i2, r2 * r2);

    float w1 = PIf / 3.0f;
    float w2 = 2.0f * PIf / 3.0f;
    float d1 = fmaf(-w1, w1, w0 * w0);
    float d2 = fmaf(-w2, w2, w0 * w0);
    float h1, h2;
    if (alg_ver == 0) {
        float n1 = (w0 * w1) / Q, k1 = (w0 * w1) / Qp;
        float n2 = (w0 * w2) / Q, k2 = (w0 * w2) / Qp;
        h1 = sqrtf(fmaf(n1, n1, d1 * d1) / fmaf(k1, k1, d1 * d1));
        h2 = sqrtf(fmaf(n2, n2, d2 * d2) / fmaf(k2, k2, d2 * d2));
    } else if (alg_ver == 1) {
        float n1 = w0 * w1 * A / Q, k1 = w0 * w1 / (Q * A);
        float n2 = w0 * w2 * A / Q, k2 = w0 * w2 / (Q * A);
        h1 = sqrtf(fmaf(n1, n1, d1 * d1) / fmaf(k1, k1, d1 * d1));
        h2 = sqrtf(fmaf(n2, n2, d2 * d2) / fmaf(k2, k2, d2 * d2));
    } else {
        /* alg_ver == 2: Qp = Q, numerator has G/Q, denom has 1/Q */
        float n1 = w0 * w1 * G / Q, k1 = w0 * w1 / Q;
        float n2 = w0 * w2 * G / Q, k2 = w0 * w2 / Q;
        h1 = sqrtf(fmaf(n1, n1, d1 * d1) / fmaf(k1, k1, d1 * d1));
        h2 = sqrtf(fmaf(n2, n2, d2 * d2) / fmaf(k2, k2, d2 * d2));
    }

    double s0d = 1.0 + (double)a1 + (double)a2;
    double M0d = s0d * s0d;
    double M1d = (double)A1f * ((double)h1 * (double)h1);
    double M2d = (double)A2f * ((double)h2 * (double)h2);
    double B1d = M0d - 2.0 * M1d + 2.0 * M2d;
    double B2d = 2.0 * M1d - (4.0 / 3.0) * M0d - (2.0 / 3.0) * M2d;
    double sB1d = sqrt(B1d);
    double Wd   = 0.5 * (s0d + sB1d);
    double b1d  = 0.5 * (s0d - sB1d);
    double disc = Wd * Wd + B2d;
    double b0d = 0.5 * (Wd + sqrt(disc));
    double b2d = Wd - b0d;

    if (inv) {
        out[0] = 1.0 / b0d; out[1] = (double)a1 / b0d; out[2] = (double)a2 / b0d;
        out[3] = b1d / b0d; out[4] = b2d / b0d;
    } else {
        out[0] = b0d; out[1] = b1d; out[2] = b2d; out[3] = (double)a1; out[4] = (double)a2;
    }
}

/* Also test: what if Q_eff = Q / sqrt(G) or Q / G or float32 factorization? */
static void test_pair(const char *name, const double pre[5], const double post[5]) {
    double pre2[10], post2[10];
    memcpy(pre2, pre, 40); memcpy(pre2+5, pre, 40);
    memcpy(post2, post, 40); memcpy(post2+5, post, 40);
    vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(pre2, 1, 2);
    vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(post2, 1, 2);
    printf("=== %s ===\n", name);
    printf("  post: %.9f %.9f %.9f %.9f %.9f\n", post[0], post[1], post[2], post[3], post[4]);
    printf("  pre : %.9f %.9f %.9f %.9f %.9f\n", pre[0], pre[1], pre[2], pre[3], pre[4]);
    for (int bi = 0; bi < 2; bi++) {
        int bs = bi ? 2 : 1;
        float xL[256]={0}, xR[256]={0}, mL[256]={0}, mR[256]={0}, yL[256]={0}, yR[256]={0};
        xL[100] = 1.0f;
        vDSP_biquadm_ResetState(sp); vDSP_biquadm_ResetState(sb);
        for (int p = 0; p < 256; p += bs) {
            const float *in1[2] = {xL+p, xR+p}; float *o1[2] = {mL+p, mR+p};
            vDSP_biquadm(sp, in1, 1, o1, 1, (vDSP_Length)bs);
            const float *in2[2] = {mL+p, mR+p}; float *o2[2] = {yL+p, yR+p};
            vDSP_biquadm(sb, in2, 1, o2, 1, (vDSP_Length)bs);
        }
        printf("  flav=0 bs=%d [100..105]: ", bs);
        for (int k=0;k<6;k++) printf("%08x ", f2u(yL[100+k]));
        printf("| [111..112]: %08x %08x\n", f2u(yL[111]), f2u(yL[112]));
    }
    /* Also check flav=1 with unit impulse at bs=512 (wait: need S_det! Wait: at unit impulse in 512, S_det=1? Check!) */
    /* Wait: on unit impulse, sat_only flav=1 with max_sat=12 dB had:
     * Oracle flav=1 [100..105]: [0.98867816, 0.00379188, 0.00755650, 0.00301106, -0.00045594, -0.00092969]
     * Let's compute y_pre * (c1 - c3*(u*u)) where S=1? Wait: if x=1 at [100], S_det on unit impulse is nonzero! */
    vDSP_biquadm_DestroySetup(sp);
    vDSP_biquadm_DestroySetup(sb);
}

int main(void) {
    printf("ORACLE flav=0 [100..105]: 3f800000 322925ba 32841208 32266ec0 3222b65a b1f59da4\n");
    printf("ORACLE flav=0 bs1[111..112]: 30c8c132 30e20e8a | bs2[111..112]: afdcfb38 30441d14\n\n");
    for (int av = 0; av <= 2; av++) {
        double pre[5], post[5];
        design_peaking_t3(10000.0f, 1.0f, +12.0f, av, 48000.0f, post);
        design_peaking_t3(10000.0f, 1.0f, -12.0f, av, 48000.0f, pre);
        char name[64];
        snprintf(name, sizeof(name), "stage08_tone3 design_peaking alg_ver=%d", av);
        test_pair(name, pre, post);
    }
    /* Also test: what if pre is +12 dB (BOOST) and post is -12 dB (CUT)?? WAIT A SECOND!! */
    for (int av = 0; av <= 2; av++) {
        double pre[5], post[5];
        design_peaking_t3(10000.0f, 1.0f, +12.0f, av, 48000.0f, pre);
        design_peaking_t3(10000.0f, 1.0f, -12.0f, av, 48000.0f, post);
        char name[64];
        snprintf(name, sizeof(name), "SWAPPED (pre=+12, post=-12) alg_ver=%d", av);
        test_pair(name, pre, post);
    }
    return 0;
}
