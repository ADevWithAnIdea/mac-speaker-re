#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void eval_pair(const char *tag, const double pre[5], const double post[5]) {
    const uint32_t o1[6] = {0x3f800000, 0x322925ba, 0x32841208, 0x32266ec0, 0x3222b65a, 0xb1f59da4};
    double pre2[10], post2[10];
    memcpy(pre2, pre, 40); memcpy(pre2+5, pre, 40);
    memcpy(post2, post, 40); memcpy(post2+5, post, 40);
    vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(pre2, 1, 2);
    vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(post2, 1, 2);
    float y1[256], y2[256];
    for (int bi = 0; bi < 2; bi++) {
        int bs = bi ? 2 : 1;
        float xL[256]={0}, xR[256]={0}, mL[256]={0}, mR[256]={0}, oL[256]={0}, oR[256]={0};
        xL[100] = 1.0f;
        vDSP_biquadm_ResetState(sp); vDSP_biquadm_ResetState(sb);
        float sf = 1.0f + 1e-6f, inv_sf = 1.0f / sf;
        for (int p = 0; p < 256; p += bs) {
            const float *in1[2] = {xL+p, xR+p}; float *o1p[2] = {mL+p, mR+p};
            vDSP_biquadm(sp, in1, 1, o1p, 1, (vDSP_Length)bs);
            for (int k = 0; k < bs; k++) { mL[p+k] = (mL[p+k] * sf) * inv_sf; mR[p+k] = (mR[p+k] * sf) * inv_sf; }
            const float *in2[2] = {mL+p, mR+p}; float *o2p[2] = {oL+p, oR+p};
            vDSP_biquadm(sb, in2, 1, o2p, 1, (vDSP_Length)bs);
        }
        memcpy(bi ? y2 : y1, oL, sizeof(oL));
    }
    int exact6 = 0;
    for (int k = 0; k < 6; k++) if (f2u(y1[100+k]) == o1[k]) exact6++;
    int b12_ok = (f2u(y1[111]) == 0x30c8c132 && f2u(y1[112]) == 0x30e20e8a &&
                  f2u(y2[111]) == 0xafdcfb38 && f2u(y2[112]) == 0x30441d14);
    float maxe = 0.0f;
    for (int k = 0; k < 6; k++) {
        float e = fabsf(y1[100+k] - u2f(o1[k]));
        if (e > maxe) maxe = e;
    }
    if (exact6 >= 2 || maxe < 2.5e-8f || b12_ok) {
        printf("%-36s ex6=%d b12=%d maxe=%.2e | [101..105]: %08x %08x %08x %08x %08x | 111/112: %08x %08x / %08x %08x\n",
               tag, exact6, b12_ok, maxe,
               f2u(y1[101]), f2u(y1[102]), f2u(y1[103]), f2u(y1[104]), f2u(y1[105]),
               f2u(y1[111]), f2u(y1[112]), f2u(y2[111]), f2u(y2[112]));
    }
    vDSP_biquadm_DestroySetup(sp);
    vDSP_biquadm_DestroySetup(sb);
}

int main(void) {
    printf("ORACLE                               ex6=6 b12=1 maxe=0.00e+00 | [101..105]: 322925ba 32841208 32266ec0 3222b65a b1f59da4 | 111/112: 30c8c132 30e20e8a / afdcfb38 30441d14\n");

    /* Sweep combinations of:
     * p_pole: 0=double exp/cos, 1=float expf/cosf, 2=float exp2f/cosf (stage08), 3=float w0 + double exp/cos
     * p_G   : 0=pow(10,12/20), 1=powf(10,12/20), 2=exp2f(12*log2(10)/20)
     * p_A   : 0=double A1/A2/h1/h2, 1=float A1/A2/h1/h2 (non-FMA), 2=float A1/A2/h1/h2 (FMA)
     * p_fac : 0=double 3pt solve, 1=float 3pt solve
     * p_inv : 0=double 1/b0, 1=float 1/b0 from double post, 2=float 1/b0 from float post
     */
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    const float  LOG2Ef = 1.4426950408889634f;
    for (int pp = 0; pp < 4; pp++) {
      for (int pg = 0; pg < 2; pg++) {
        for (int pa = 0; pa < 3; pa++) {
          for (int pf = 0; pf < 2; pf++) {
            for (int pi = 0; pi < 3; pi++) {
                double w0d = 2.0 * PId * 10000.0 / 48000.0;
                float  w0f = (pp == 2) ? (float)w0d : (2.0f * PIf * 10000.0f / 48000.0f);
                double Gd = (pg == 0) ? pow(10.0, 12.0 / 20.0) : (double)powf(10.0f, 12.0f / 20.0f);
                float  Gf = (float)Gd;
                double a1, a2;
                if (pp == 0) {
                    double sig = w0d / 2.0;
                    a1 = -2.0 * exp(-sig) * cos(sqrt(w0d*w0d - sig*sig));
                    a2 = exp(-2.0 * sig);
                } else if (pp == 1) {
                    float sig = w0f / 2.0f;
                    a1 = (float)(-2.0f * expf(-sig) * cosf(sqrtf(w0f*w0f - sig*sig)));
                    a2 = (float)(expf(-2.0f * sig));
                } else if (pp == 2) {
                    float sig = w0f / 2.0f;
                    float sw = sig / w0f;
                    a1 = (float)(-2.0f * exp2f(-sig * LOG2Ef) * cosf(w0f * sqrtf(1.0f - sw * sw)));
                    a2 = (float)(exp2f(-2.0f * sig * LOG2Ef));
                } else {
                    double sig = (double)w0f / 2.0;
                    a1 = -2.0 * exp(-sig) * cos(sqrt((double)w0f*(double)w0f - sig*sig));
                    a2 = exp(-2.0 * sig);
                }
                double A1, A2, h1_sq, h2_sq;
                if (pa == 0) {
                    double s32 = sqrt(3.0) * 0.5;
                    double r1 = 1.0 + 0.5*a1 - 0.5*a2, i1 = s32*(a1 + a2);
                    double r2 = 1.0 - 0.5*a1 - 0.5*a2, i2 = s32*(a1 - a2);
                    A1 = r1*r1 + i1*i1; A2 = r2*r2 + i2*i2;
                    double w1 = PId/3.0, w2 = 2.0*PId/3.0;
                    double d1 = w0d*w0d - w1*w1, d2 = w0d*w0d - w2*w2;
                    double n1 = w0d*w1*Gd, k1 = w0d*w1;
                    double n2 = w0d*w2*Gd, k2 = w0d*w2;
                    h1_sq = (d1*d1 + n1*n1) / (d1*d1 + k1*k1);
                    h2_sq = (d2*d2 + n2*n2) / (d2*d2 + k2*k2);
                } else {
                    float a1f = (float)a1, a2f = (float)a2;
                    float s32 = 0.8660254037844386f;
                    float r1 = 1.0f + 0.5f*a1f - 0.5f*a2f, i1 = s32*(a1f + a2f);
                    float r2 = 1.0f - 0.5f*a1f - 0.5f*a2f, i2 = s32*(a1f - a2f);
                    float A1f = (pa == 2) ? fmaf(i1,i1,r1*r1) : (r1*r1 + i1*i1);
                    float A2f = (pa == 2) ? fmaf(i2,i2,r2*r2) : (r2*r2 + i2*i2);
                    float w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
                    float d1 = (pa == 2) ? fmaf(-w1,w1,w0f*w0f) : (w0f*w0f - w1*w1);
                    float d2 = (pa == 2) ? fmaf(-w2,w2,w0f*w0f) : (w0f*w0f - w2*w2);
                    float n1 = w0f*w1*Gf, k1 = w0f*w1;
                    float n2 = w0f*w2*Gf, k2 = w0f*w2;
                    float h1 = (pa == 2) ? sqrtf(fmaf(n1,n1,d1*d1)/fmaf(k1,k1,d1*d1))
                                         : sqrtf((d1*d1+n1*n1)/(d1*d1+k1*k1));
                    float h2 = (pa == 2) ? sqrtf(fmaf(n2,n2,d2*d2)/fmaf(k2,k2,d2*d2))
                                         : sqrtf((d2*d2+n2*n2)/(d2*d2+k2*k2));
                    A1 = A1f; A2 = A2f; h1_sq = (double)h1*(double)h1; h2_sq = (double)h2*(double)h2;
                }
                double b0, b1, b2;
                if (pf == 0) {
                    double s0 = 1.0 + a1 + a2;
                    double M0 = s0*s0, M1 = A1*h1_sq, M2 = A2*h2_sq;
                    double B1 = M0 - 2.0*M1 + 2.0*M2;
                    double B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
                    double sB1 = sqrt(B1);
                    double W = 0.5*(s0 + sB1); b1 = 0.5*(s0 - sB1);
                    b0 = 0.5*(W + sqrt(W*W + B2)); b2 = W - b0;
                } else {
                    float s0 = 1.0f + (float)a1 + (float)a2;
                    float M0 = s0*s0, M1 = (float)A1*(float)h1_sq, M2 = (float)A2*(float)h2_sq;
                    float B1 = M0 - 2.0f*M1 + 2.0f*M2;
                    float B2 = 2.0f*M1 - (4.0f/3.0f)*M0 - (2.0f/3.0f)*M2;
                    float sB1 = sqrtf(B1);
                    float W = 0.5f*(s0 + sB1); b1 = 0.5f*(s0 - sB1);
                    b0 = 0.5f*(W + sqrtf(W*W + B2)); b2 = W - (float)b0;
                }
                double post[5] = {b0, b1, b2, a1, a2};
                double pre[5];
                if (pi == 0) {
                    pre[0] = 1.0/b0; pre[1] = a1/b0; pre[2] = a2/b0; pre[3] = b1/b0; pre[4] = b2/b0;
                } else if (pi == 1) {
                    float inv = (float)(1.0/b0);
                    pre[0] = inv; pre[1] = (float)(a1*inv); pre[2] = (float)(a2*inv);
                    pre[3] = (float)(b1*inv); pre[4] = (float)(b2*inv);
                } else {
                    float b0f=(float)b0, b1f=(float)b1, b2f=(float)b2, a1f=(float)a1, a2f=(float)a2;
                    post[0]=b0f; post[1]=b1f; post[2]=b2f; post[3]=a1f; post[4]=a2f;
                    pre[0]=1.0f/b0f; pre[1]=a1f/b0f; pre[2]=a2f/b0f; pre[3]=b1f/b0f; pre[4]=b2f/b0f;
                }
                char tag[64];
                snprintf(tag, sizeof(tag), "pp=%d pg=%d pa=%d pf=%d pi=%d", pp, pg, pa, pf, pi);
                eval_pair(tag, pre, post);
            }
          }
        }
      }
    }
    return 0;
}
