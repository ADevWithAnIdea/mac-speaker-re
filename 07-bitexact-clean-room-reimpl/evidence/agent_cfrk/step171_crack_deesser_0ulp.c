#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Compute peaking EQ boost (+12 dB) and cut (-12 dB) in several ways:
 * mode 0: 3-point in double, inverse in double
 * mode 1: 3-point in float32, inverse in float32
 * mode 2: 3-point in double -> cast post to float32 -> inverse in float32
 * mode 3: 3-point in double independently for +12 dB AND -12 dB! (Wait: check!)
 * mode 4: RBJ peaking EQ in double / float32 (check how close!)
 * mode 5: Vicanek / Matched peaking EQ (w0 = 2*pi*f/sr, phi0 = sin^2(w0/2), exact matched poles+zeros!)
 */
static void design_peaking(int mode, double freq, double dB, double Q, double sr, double out[5]) {
    if (mode == 0 || mode == 2 || mode == 3) {
        double w0 = 2.0 * M_PI * freq / sr;
        double G  = pow(10.0, dB / 20.0);
        double sig = w0 / (2.0 * Q);
        double a1 = -2.0 * exp(-sig) * cos(sqrt(w0 * w0 - sig * sig));
        double a2 = exp(-2.0 * sig);
        double s32 = sqrt(3.0) * 0.5;
        double r1 = 1.0 + 0.5 * a1 - 0.5 * a2, i1 = s32 * (a1 + a2);
        double r2 = 1.0 - 0.5 * a1 - 0.5 * a2, i2 = s32 * (a1 - a2);
        double A1 = r1 * r1 + i1 * i1, A2 = r2 * r2 + i2 * i2;
        double w1 = M_PI / 3.0, w2 = 2.0 * M_PI / 3.0;
        double d1 = w0 * w0 - w1 * w1, d2 = w0 * w0 - w2 * w2;
        double n1 = w0 * w1 * G / Q, k1 = w0 * w1 / Q;
        double n2 = w0 * w2 * G / Q, k2 = w0 * w2 / Q;
        double h1_sq = (d1 * d1 + n1 * n1) / (d1 * d1 + k1 * k1);
        double h2_sq = (d2 * d2 + n2 * n2) / (d2 * d2 + k2 * k2);
        double s0 = 1.0 + a1 + a2;
        double M0 = s0 * s0, M1 = A1 * h1_sq, M2 = A2 * h2_sq;
        double B1 = M0 - 2.0 * M1 + 2.0 * M2;
        double B2 = 2.0 * M1 - (4.0 / 3.0) * M0 - (2.0 / 3.0) * M2;
        double sB1 = sqrt(B1);
        double W = 0.5 * (s0 + sB1), b1 = 0.5 * (s0 - sB1);
        double b0 = 0.5 * (W + sqrt(W * W + B2)), b2 = W - b0;
        out[0]=b0; out[1]=b1; out[2]=b2; out[3]=a1; out[4]=a2;
    } else if (mode == 1) {
        float w0 = 2.0f * (float)M_PI * (float)freq / (float)sr;
        float G  = powf(10.0f, (float)dB / 20.0f);
        float Qf = (float)Q;
        float sig = w0 / (2.0f * Qf);
        float a1 = -2.0f * expf(-sig) * cosf(sqrtf(w0 * w0 - sig * sig));
        float a2 = expf(-2.0f * sig);
        float s32 = sqrtf(3.0f) * 0.5f;
        float r1 = 1.0f + 0.5f * a1 - 0.5f * a2, i1 = s32 * (a1 + a2);
        float r2 = 1.0f - 0.5f * a1 - 0.5f * a2, i2 = s32 * (a1 - a2);
        float A1 = r1 * r1 + i1 * i1, A2 = r2 * r2 + i2 * i2;
        float w1 = (float)M_PI / 3.0f, w2 = 2.0f * (float)M_PI / 3.0f;
        float d1 = w0 * w0 - w1 * w1, d2 = w0 * w0 - w2 * w2;
        float n1 = w0 * w1 * G / Qf, k1 = w0 * w1 / Qf;
        float n2 = w0 * w2 * G / Qf, k2 = w0 * w2 / Qf;
        float h1_sq = (d1 * d1 + n1 * n1) / (d1 * d1 + k1 * k1);
        float h2_sq = (d2 * d2 + n2 * n2) / (d2 * d2 + k2 * k2);
        float s0 = 1.0f + a1 + a2;
        float M0 = s0 * s0, M1 = A1 * h1_sq, M2 = A2 * h2_sq;
        float B1 = M0 - 2.0f * M1 + 2.0f * M2;
        float B2 = 2.0f * M1 - (4.0f / 3.0f) * M0 - (2.0f / 3.0f) * M2;
        float sB1 = sqrtf(B1);
        float W = 0.5f * (s0 + sB1), b1 = 0.5f * (s0 - sB1);
        float b0 = 0.5f * (W + sqrtf(W * W + B2)), b2 = W - b0;
        out[0]=b0; out[1]=b1; out[2]=b2; out[3]=a1; out[4]=a2;
    } else if (mode == 4) {
        /* Vicanek 2016 matched peaking EQ (exact!) */
        double w0 = 2.0 * M_PI * freq / sr;
        double G  = pow(10.0, dB / 20.0);
        double q  = w0 / (2.0 * Q);
        double a1 = -2.0 * exp(-q) * cos(sqrt(w0 * w0 - q * q));
        double a2 = exp(-2.0 * q);
        double A0 = (1.0 + a1 + a2) * (1.0 + a1 + a2);
        double A1 = (1.0 - a1 + a2) * (1.0 - a1 + a2);
        double A2 = -4.0 * a2;
        double phi0 = sin(0.5 * w0); phi0 *= phi0;
        double R1 = (A0 * phi0 + A1 * (1.0 - phi0) + A2 * phi0 * (1.0 - phi0)) * G * G;
        /* Actually Vicanek matches DC (0), Nyquist (pi), and w0:
         * B0 = A0, B1 = A1 * H(pi)^2, B2 = (R1 - B0*(1-phi0)^2 - B1*phi0^2) / (phi0*(1-phi0))? Wait check! */
        double h_pi = ((w0*w0 - M_PI*M_PI)*(w0*w0 - M_PI*M_PI) + (w0*M_PI*G/Q)*(w0*M_PI*G/Q))
                    / ((w0*w0 - M_PI*M_PI)*(w0*w0 - M_PI*M_PI) + (w0*M_PI/Q)*(w0*M_PI/Q));
        double B0 = A0;
        double B1 = A1 * h_pi;
        double den_w0 = A0 * (1.0 - phi0) * (1.0 - phi0) + A1 * phi0 * phi0 + A2 * phi0 * (1.0 - phi0); /* Wait: Vicanek uses (1-phi0) not (1-phi0)^2! */
        /* Correct Vicanek: |A(w)|^2 = A0*(1-phi)^2? No: |A(w)|^2 = A0*(1-phi) + A1*phi + A2*4*phi*(1-phi) where A0=(1+a1+a2)^2, A1=(1-a1+a2)^2, A2=-4*a2! */
        double Aw0 = A0*(1.0 - phi0) + A1*phi0 + A2*phi0*(1.0 - phi0); /* wait: cos(w)=1-2phi -> (1+a1+a2)^2*(1-phi) + (1-a1+a2)^2*phi - 4*a2*phi*(1-phi)? Check at phi=0.5: (1+a2)^2 + a1^2 - a2 = (1+a2)^2 - a2 + a1^2 != (1-a2)^2+a1^2! Need 4*phi*(1-phi)! */
        double Aw0_c = A0*(1.0 - phi0) + A1*phi0 + (-4.0*a2)*phi0*(1.0 - phi0); /* wait: at phi=0.5: 0.5*(1+a1+a2)^2+0.5*(1-a1+a2)^2 - a2 = (1+a2)^2 + a1^2 - a2; actual |1+a1*(-i)+a2*(-1)|^2 = (1-a2)^2 + a1^2 = (1+a2)^2 - 4a2 + a1^2! So coeff is -4*a2 * 4*phi*(1-phi) = -16*a2*phi*(1-phi)! */
        (void)R1; (void)den_w0; (void)Aw0; (void)Aw0_c;
        double Aw0_e = A0*(1.0 - phi0) + A1*phi0 - 16.0*a2*phi0*(1.0 - phi0); /* wait check: A2 = -4*a2 -> 4*A2*phi*(1-phi) = -16*a2*phi*(1-phi) -> at phi=0.5: -4*a2! EXACT! */
        /*Wait: for B, |B(w)|^2 = B0*(1-phi) + B1*phi + 4*B2*phi*(1-phi), where B2 = -4*b0*b2! Wait: at phi=0.5: (b0-b2)^2+b1^2 = (b0+b2)^2-4b0b2+b1^2! Yes, B2 = -4*b0*b2, coeff is 4*phi*(1-phi)! */
        double Bw0 = Aw0_e * G * G;
        double B2 = (Bw0 - B0*(1.0 - phi0) - B1*phi0) / (4.0 * phi0 * (1.0 - phi0));
        double W = 0.5 * (sqrt(B0) + sqrt(B1));
        double b1 = 0.5 * (sqrt(B0) - sqrt(B1));
        double b0 = 0.5 * (W + sqrt(W*W + B2));
        double b2 = W - b0;
        out[0]=b0; out[1]=b1; out[2]=b2; out[3]=a1; out[4]=a2;
    }
}

int main(void) {
    /* Compare against Oracle DeEsser flav=0 AND flav=1 on unit impulse!
     * Oracle flav=0 bs1[100..105]: 3f800000 322925ba 32841208 32266ec0 3222b65a b1f59da4
     * Oracle flav=0 bs1[111..112]: 30c8c132 30e20e8a
     * Oracle flav=0 bs2[111..112]: afdcfb38 30441d14
     */
    const uint32_t o0_bs1[6] = {0x3f800000, 0x322925ba, 0x32841208, 0x32266ec0, 0x3222b65a, 0xb1f59da4};
    printf("ORACLE flav=0 [100..105]: ");
    for (int k=0;k<6;k++) printf("%08x ", o0_bs1[k]);
    printf("\nORACLE flav=0 bs1[111..112]: 30c8c132 30e20e8a  bs2[111..112]: afdcfb38 30441d14\n\n");

    for (int mode = 0; mode <= 4; mode++) {
        double post[5], pre[5];
        design_peaking(mode, 10000.0, 12.0, 1.0, 48000.0, post);
        if (mode == 2) {
            float b0=(float)post[0], b1=(float)post[1], b2=(float)post[2], a1=(float)post[3], a2=(float)post[4];
            post[0]=b0; post[1]=b1; post[2]=b2; post[3]=a1; post[4]=a2;
            pre[0]=(float)(1.0f/b0); pre[1]=(float)(a1/b0); pre[2]=(float)(a2/b0);
            pre[3]=(float)(b1/b0); pre[4]=(float)(b2/b0);
        } else if (mode == 1) {
            float b0=(float)post[0], b1=(float)post[1], b2=(float)post[2], a1=(float)post[3], a2=(float)post[4];
            pre[0]=1.0f/b0; pre[1]=a1/b0; pre[2]=a2/b0; pre[3]=b1/b0; pre[4]=b2/b0;
        } else if (mode == 3) {
            design_peaking(0, 10000.0, -12.0, 1.0, 48000.0, pre);
        } else {
            pre[0]=1.0/post[0]; pre[1]=post[3]/post[0]; pre[2]=post[4]/post[0];
            pre[3]=post[1]/post[0]; pre[4]=post[2]/post[0];
        }
        double pre2[10], post2[10];
        memcpy(pre2, pre, 40); memcpy(pre2+5, pre, 40);
        memcpy(post2, post, 40); memcpy(post2+5, post, 40);
        vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(pre2, 1, 2);
        vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(post2, 1, 2);
        printf("mode=%d (b0_post=%.9f b1=%.9f b2=%.9f a1=%.9f a2=%.9f):\n", mode, post[0], post[1], post[2], post[3], post[4]);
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
            printf("  bs=%d [100..105]: %08x %08x %08x %08x %08x %08x | [111..112]: %08x %08x\n",
                   bs, f2u(yL[100]), f2u(yL[101]), f2u(yL[102]), f2u(yL[103]), f2u(yL[104]), f2u(yL[105]),
                   f2u(yL[111]), f2u(yL[112]));
        }
        vDSP_biquadm_DestroySetup(sp); vDSP_biquadm_DestroySetup(sb);
    }
    return 0;
}
