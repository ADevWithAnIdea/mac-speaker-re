#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Test ALL float32 / double / FMA / non-FMA variants of 3-point peaking EQ at BOTH:
 *  - f=5000, dB=12, Q=1 (target b0_pre diff from double = +7.12e-7 -> b0_pre ≈ 0.50235413!)
 *  - f=10000, dB=12, Q=1 (target flav=0 [101..105] = 322925ba 32841208 32266ec0 3222b65a b1f59da4)
 *  - ALSO test: what if pre is computed DIRECTLY from design(-12 dB) vs 1/H(+12 dB)?
 *    (Remember step171 mode=3 had y[100]=1.728 because G=10^(-12/20) failed B1? No, check!)
 *  - ALSO test: what if w1, w2 are DIFFERENT from pi/3, 2*pi/3 (e.g. w1 = w0, w2 = pi -> Vicanek)? No, Vicanek had b0_post=2.48!
 *  - ALSO test: what if DeEsser uses 4-point or different analog prototype |H(w)|^2 or float32 tan/cos/exp/sqrt?
 */
static float test_f5k(int pp, int pg, int pa, int pf, int inv_m) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float LOG2Ef = 1.4426950408889634f;
    float f0 = 5000.0f, Q = 1.0f, dB = 12.0f, sr = 48000.0f;
    float w0 = (pp == 2) ? (float)(2.0*PId*(double)f0/(double)sr) : (2.0f*PIf*f0/sr);
    float G  = (pg == 0) ? (float)pow(10.0, dB/20.0) : (pg == 1 ? powf(10.0f, dB/20.0f) : __exp10f(dB/20.0f));
    float sig = w0 / (2.0f * Q);
    float a1, a2;
    if (pp == 0) {
        double w0d = 2.0*PId*f0/sr, sd = w0d/(2.0*Q);
        a1 = (float)(-2.0*exp(-sd)*cos(sqrt(w0d*w0d-sd*sd)));
        a2 = (float)(exp(-2.0*sd));
    } else if (pp == 1) {
        a1 = -2.0f * expf(-sig) * cosf(sqrtf(w0*w0 - sig*sig));
        a2 = expf(-2.0f * sig);
    } else {
        float sw = sig / w0;
        a1 = -2.0f * exp2f(-sig * LOG2Ef) * cosf(w0 * sqrtf(1.0f - sw*sw));
        a2 = exp2f(-2.0f * sig * LOG2Ef);
    }
    float s32 = sqrtf(3.0f) * 0.5f;
    float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32*(a1+a2);
    float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32*(a1-a2);
    float A1 = r1*r1 + i1*i1, A2 = r2*r2 + i2*i2;
    float w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
    float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
    float n1 = w0*w1*G/Q, k1 = w0*w1/Q;
    float n2 = w0*w2*G/Q, k2 = w0*w2/Q;
    float h1_sq, h2_sq;
    if (pa == 0) {
        h1_sq = (d1*d1 + n1*n1) / (d1*d1 + k1*k1);
        h2_sq = (d2*d2 + n2*n2) / (d2*d2 + k2*k2);
    } else {
        float h1 = sqrtf((d1*d1 + n1*n1) / (d1*d1 + k1*k1));
        float h2 = sqrtf((d2*d2 + n2*n2) / (d2*d2 + k2*k2));
        h1_sq = h1 * h1; h2_sq = h2 * h2;
    }
    float s0 = 1.0f + a1 + a2;
    float M0 = s0*s0, M1 = A1*h1_sq, M2 = A2*h2_sq;
    float B1 = M0 - 2.0f*M1 + 2.0f*M2;
    float B2 = 2.0f*M1 - (4.0f/3.0f)*M0 - (2.0f/3.0f)*M2;
    float sB1 = sqrtf(B1);
    float W = 0.5f*(s0 + sB1);
    float b0 = 0.5f*(W + sqrtf(W*W + B2));
    (void)pf; (void)inv_m;
    return 1.0f / b0;
}

int main(void) {
    /* Double reference at f=5000: b0_pre_d = 0.502353420, target = 0.502354132 (+7.12e-7!) */
    double ref5k = 0.502353420;
    printf("f=5k target diff = +7.12e-07 (b0_pre = 0.502354132)\n");
    for (int pp=0;pp<3;pp++)
    for (int pg=0;pg<3;pg++)
    for (int pa=0;pa<2;pa++) {
        float b0p = test_f5k(pp, pg, pa, 1, 0);
        printf("  pp=%d pg=%d pa=%d -> b0_pre=%.9f diff=%+.2e\n", pp, pg, pa, b0p, (double)b0p - ref5k);
    }

    /* NOW ALSO run step175's exact flav=0 check with FMA ON (compiled without -ffp-contract=off)
     * AND also check float32 3pt with Q_inv / alternative B1, B2 algebraic forms! */
    const uint32_t o1[6] = {0x3f800000, 0x322925ba, 0x32841208, 0x32266ec0, 0x3222b65a, 0xb1f59da4};
    printf("\nTesting float32 FMA 3-point on f=10k flav=0:\n");
    printf("ORACLE: 322925ba 32841208 32266ec0 3222b65a b1f59da4 | 111/112: 30c8c132 30e20e8a / afdcfb38 30441d14\n");
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float LOG2Ef = 1.4426950408889634f;
    for (int pp=0;pp<3;pp++)
    for (int pg=0;pg<3;pg++)
    for (int pa=0;pa<2;pa++)
    for (int pi=0;pi<2;pi++) {
        float f0 = 10000.0f, Q = 1.0f, dB = 12.0f, sr = 48000.0f;
        float w0 = (pp == 2) ? (float)(2.0*PId*(double)f0/(double)sr) : (2.0f*PIf*f0/sr);
        float G  = (pg == 0) ? (float)pow(10.0, dB/20.0) : (pg == 1 ? powf(10.0f, dB/20.0f) : __exp10f(dB/20.0f));
        float sig = w0 / (2.0f * Q);
        float a1, a2;
        if (pp == 0) {
            double w0d = 2.0*PId*f0/sr, sd = w0d/(2.0*Q);
            a1 = (float)(-2.0*exp(-sd)*cos(sqrt(w0d*w0d-sd*sd)));
            a2 = (float)(exp(-2.0*sd));
        } else if (pp == 1) {
            a1 = -2.0f * expf(-sig) * cosf(sqrtf(w0*w0 - sig*sig));
            a2 = expf(-2.0f * sig);
        } else {
            float sw = sig / w0;
            a1 = -2.0f * exp2f(-sig * LOG2Ef) * cosf(w0 * sqrtf(1.0f - sw*sw));
            a2 = exp2f(-2.0f * sig * LOG2Ef);
        }
        float s32 = sqrtf(3.0f) * 0.5f;
        float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32*(a1+a2);
        float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32*(a1-a2);
        float A1 = r1*r1 + i1*i1, A2 = r2*r2 + i2*i2;
        float w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
        float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
        float n1 = w0*w1*G/Q, k1 = w0*w1/Q;
        float n2 = w0*w2*G/Q, k2 = w0*w2/Q;
        float h1_sq = (pa==0) ? ((d1*d1+n1*n1)/(d1*d1+k1*k1)) : (sqrtf((d1*d1+n1*n1)/(d1*d1+k1*k1))*sqrtf((d1*d1+n1*n1)/(d1*d1+k1*k1)));
        float h2_sq = (pa==0) ? ((d2*d2+n2*n2)/(d2*d2+k2*k2)) : (sqrtf((d2*d2+n2*n2)/(d2*d2+k2*k2))*sqrtf((d2*d2+n2*n2)/(d2*d2+k2*k2)));
        float s0 = 1.0f + a1 + a2;
        float M0 = s0*s0, M1 = A1*h1_sq, M2 = A2*h2_sq;
        float B1 = M0 - 2.0f*M1 + 2.0f*M2;
        float B2 = 2.0f*M1 - (4.0f/3.0f)*M0 - (2.0f/3.0f)*M2;
        float sB1 = sqrtf(B1);
        float W = 0.5f*(s0 + sB1), b1 = 0.5f*(s0 - sB1);
        float b0 = 0.5f*(W + sqrtf(W*W + B2)), b2 = W - b0;
        double post2[10] = {b0,b1,b2,a1,a2, b0,b1,b2,a1,a2};
        double pre2[10];
        if (pi == 0) {
            float inv = 1.0f/b0;
            double p[5] = {inv, a1*inv, a2*inv, b1*inv, b2*inv};
            memcpy(pre2, p, 40); memcpy(pre2+5, p, 40);
        } else {
            double p[5] = {1.0f/b0, a1/b0, a2/b0, b1/b0, b2/b0};
            memcpy(pre2, p, 40); memcpy(pre2+5, p, 40);
        }
        vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(pre2, 1, 2);
        vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(post2, 1, 2);
        float y1[256], y2[256];
        for (int bi=0;bi<2;bi++) {
            int bs = bi?2:1;
            float xL[256]={0}, xR[256]={0}, mL[256]={0}, mR[256]={0}, oL[256]={0}, oR[256]={0};
            xL[100]=1.0f;
            vDSP_biquadm_ResetState(sp); vDSP_biquadm_ResetState(sb);
            for (int p=0;p<256;p+=bs) {
                const float *i1p[2]={xL+p,xR+p}; float *o1p[2]={mL+p,mR+p};
                vDSP_biquadm(sp,i1p,1,o1p,1,bs);
                const float *i2p[2]={mL+p,mR+p}; float *o2p[2]={oL+p,oR+p};
                vDSP_biquadm(sb,i2p,1,o2p,1,bs);
            }
            memcpy(bi?y2:y1, oL, sizeof(oL));
        }
        int ex = 0; for (int k=0;k<6;k++) if (f2u(y1[100+k])==o1[k]) ex++;
        if (ex >= 2 || (f2u(y1[101])==o1[1])) {
            printf("HIT pp=%d pg=%d pa=%d pi=%d (ex=%d): %08x %08x %08x %08x %08x | %08x %08x / %08x %08x\n",
                   pp, pg, pa, pi, ex, f2u(y1[101]), f2u(y1[102]), f2u(y1[103]), f2u(y1[104]), f2u(y1[105]),
                   f2u(y1[111]), f2u(y1[112]), f2u(y2[111]), f2u(y2[112]));
        }
        vDSP_biquadm_DestroySetup(sp); vDSP_biquadm_DestroySetup(sb);
    }
    return 0;
}
