#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    /* Exact bilinear Butter2 @ 1000 Hz */
    double K = tan(M_PI * 1000.0 / 48000.0);
    double q = 1.0 / sqrt(2.0);
    double norm = 1.0 / (1.0 + K / q + K * K);
    double cd[5] = { norm, -2.0 * norm, norm, 2.0 * (K * K - 1.0) * norm, (1.0 - K / q + K * K) * norm };
    float cf[5] = { (float)cd[0], (float)cd[1], (float)cd[2], (float)cd[3], (float)cd[4] };

    /* Oracle targets for i = 0, 1, 2, 3, 4, 17:
     * bs1: 0x3f695dbe, 0xbe2c5f60, 0xbe1b2a29, 0xbe0a6f2d, 0xbdf4b9b7, 0x38ebc56c
     * bs2: 0x3f695dbe, 0xbe2c5f60, 0xbe1b2a27, 0xbe0a6f2a, 0xbdf4b9b0, 0x38ebcdcf
     */
    const uint32_t ob1[6] = {0x3f695dbe, 0xbe2c5f60, 0xbe1b2a29, 0xbe0a6f2d, 0xbdf4b9b7, 0x38ebc56c};
    const uint32_t ob2[6] = {0x3f695dbe, 0xbe2c5f60, 0xbe1b2a27, 0xbe0a6f2a, 0xbdf4b9b0, 0x38ebcdcf};
    int idxs[6] = {0, 1, 2, 3, 4, 17};

    printf("ORACLE bs1: "); for (int k=0;k<6;k++) printf("%08x ", ob1[k]); printf("\n");
    printf("ORACLE bs2: "); for (int k=0;k<6;k++) printf("%08x ", ob2[k]); printf("\n\n");

    /* 1. Test vDSP_deq22 at bs=1, 2, 4, 64 */
    for (int bi = 0; bi < 4; bi++) {
        int bs = (bi==0)?1:(bi==1)?2:(bi==2)?4:64;
        float x[66] = {0}, y[66] = {0};
        x[2] = 1.0f;
        for (int p = 0; p < 64; p += bs) {
            vDSP_deq22(x + p, 1, cf, y + p, 1, (vDSP_Length)bs);
        }
        printf("vDSP_deq22 bs=%2d: ", bs);
        for (int k=0;k<6;k++) printf("%08x ", f2u(y[2 + idxs[k]]));
        printf("\n");
    }

    /* 2. Test vDSP_biquad at bs=1, 2, 4, 64 */
    vDSP_biquad_Setup sb = vDSP_biquad_CreateSetup(cd, 1);
    for (int bi = 0; bi < 4; bi++) {
        int bs = (bi==0)?1:(bi==1)?2:(bi==2)?4:64;
        float x[64] = {0}, y[64] = {0}, del[4] = {0};
        x[0] = 1.0f;
        for (int p = 0; p < 64; p += bs)
            vDSP_biquad(sb, del, x + p, 1, y + p, 1, (vDSP_Length)bs);
        printf("vDSP_biquad bs=%2d: ", bs);
        for (int k=0;k<6;k++) printf("%08x ", f2u(y[idxs[k]]));
        printf("\n");
    }

    /* 3. Test vDSP_biquadm (2ch x 1sec) at bs=1, 2, 4, 64 */
    double cd2[10]; memcpy(cd2, cd, 40); memcpy(cd2+5, cd, 40);
    vDSP_biquadm_Setup sbm = vDSP_biquadm_CreateSetup(cd2, 1, 2);
    for (int bi = 0; bi < 4; bi++) {
        int bs = (bi==0)?1:(bi==1)?2:(bi==2)?4:64;
        float xL[64]={0}, xR[64]={0}, yL[64]={0}, yR[64]={0};
        xL[0] = 1.0f;
        vDSP_biquadm_ResetState(sbm);
        for (int p = 0; p < 64; p += bs) {
            const float *ins[2] = {xL + p, xR + p};
            float *outs[2] = {yL + p, yR + p};
            vDSP_biquadm(sbm, ins, 1, outs, 1, (vDSP_Length)bs);
        }
        printf("vDSP_biquadm bs=%2d: ", bs);
        for (int k=0;k<6;k++) printf("%08x ", f2u(yL[idxs[k]]));
        printf("\n");
    }

    /* 4. Test scalar DF-I, DF-II, TDF-II (f32, FMA & non-FMA) with both bilinear-double->f32 and bilinear-f32 and RBJ-f32! */
    const char *names[] = {"TDF2_nofma", "TDF2_fma", "DF1_nofma", "DF1_fma", "DF2_nofma", "DF2_fma"};
    for (int m = 0; m < 6; m++) {
        float y[64] = {0};
        float b0=cf[0], b1=cf[1], b2=cf[2], a1=cf[3], a2=cf[4];
        float s1=0, s2=0, x1=0, x2=0, y1=0, y2=0;
        for (int i = 0; i < 64; i++) {
            float x = (i == 0) ? 1.0f : 0.0f, o = 0;
            if (m == 0) { o = b0*x + s1; s1 = b1*x - a1*o + s2; s2 = b2*x - a2*o; }
            else if (m == 1) { o = fmaf(b0,x,s1); s1 = fmaf(-a1,o,fmaf(b1,x,s2)); s2 = fmaf(b2,x,-a2*o); }
            else if (m == 2) { o = b0*x + b1*x1 + b2*x2 - a1*y1 - a2*y2; x2=x1; x1=x; y2=y1; y1=o; }
            else if (m == 3) { o = fmaf(-a2,y2,fmaf(-a1,y1,fmaf(b2,x2,fmaf(b1,x1,b0*x)))); x2=x1; x1=x; y2=y1; y1=o; }
            else if (m == 4) { float w = x - a1*s1 - a2*s2; o = b0*w + b1*s1 + b2*s2; s2=s1; s1=w; }
            else { float w = fmaf(-a2,s2,fmaf(-a1,s1,x)); o = fmaf(b2,s2,fmaf(b1,s1,b0*w)); s2=s1; s1=w; }
            y[i] = o;
        }
        printf("%-14s: ", names[m]);
        for (int k=0;k<6;k++) printf("%08x ", f2u(y[idxs[k]]));
        printf("\n");
    }
    return 0;
}
