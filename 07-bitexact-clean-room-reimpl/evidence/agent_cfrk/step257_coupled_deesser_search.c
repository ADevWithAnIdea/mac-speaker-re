#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Coupled search over post[0..4] around step248 meas = {40251ee5, bfc94308, be35e2f9, bee14fda, 3e8a4958}
 * matching EXACT oracle bs=1 and bs=64 output on xL[0]=0.5, xR[0]=0.3 (flav=0)!
 * Oracle yL[0..5] = {0x3f000000, 0x31a925ba, 0x32041208, 0x31a66ec0, 0x31a2b65a, 0xb1759da4}
 */
int main(void) {
    const uint32_t target[6] = {0x3f000000u, 0x31a925bau, 0x32041208u, 0x31a66ec0u, 0x31a2b65au, 0xb1759da4u};
    const uint32_t p0[5] = {0x40251ee4u, 0xbfc94309u, 0xbe35e2f6u, 0xbee14fd7u, 0x3e8a4959u};
    float xL[16]={0}, xR[16]={0}; xL[0]=0.5f; xR[0]=0.3f;

    /* Search post[0..4] in [-4..+4], with BOTH double-inv pre and float32-inv pre! */
    int best_ex = 0; double best_e = 1e9;
    for (int inv_m = 0; inv_m < 2; inv_m++)
    for (int d0 = -3; d0 <= 3; d0++)
    for (int d1 = -3; d1 <= 3; d1++)
    for (int d3 = -4; d3 <= 5; d3++) {
        /* Quick filter on y[0] and y[1] before calling vDSP_biquadm! */
        double b0 = (double)u2f(p0[0] + (uint32_t)d0);
        double b1 = (double)u2f(p0[1] + (uint32_t)d1);
        double a1 = (double)u2f(p0[3] + (uint32_t)d3);
        float pb0 = inv_m ? (1.0f/(float)b0) : (float)(1.0/b0);
        float pb1 = inv_m ? ((float)a1/(float)b0) : (float)(a1/b0);
        float pa1 = inv_m ? ((float)b1/(float)b0) : (float)(b1/b0);
        /* m0 = 0.5*pb0, m1 = 0.5*(pb1 - pa1*pb0), y0 = b0*m0, y1 = b0*m1 + b1*m0 - a1*y0 */
        float m0 = 0.5f*pb0, m1 = fmaf(-pa1, m0, 0.5f*pb1);
        float y0 = (float)b0*m0;
        float y1 = fmaf(-(float)a1, y0, fmaf((float)b1, m0, (float)b0*m1));
        if (fabsf(y1 - u2f(target[1])) > 1.5e-8f) continue;

        for (int d2 = -4; d2 <= 5; d2++)
        for (int d4 = -3; d4 <= 3; d4++) {
            double b2 = (double)u2f(p0[2] + (uint32_t)d2);
            double a2 = (double)u2f(p0[4] + (uint32_t)d4);
            double pre[5], post[5] = {b0, b1, b2, a1, a2};
            if (inv_m) {
                float fb0=(float)b0, fb1=(float)b1, fb2=(float)b2, fa1=(float)a1, fa2=(float)a2;
                pre[0]=1.0f/fb0; pre[1]=fa1/fb0; pre[2]=fa2/fb0; pre[3]=fb1/fb0; pre[4]=fb2/fb0;
            } else {
                pre[0]=1.0/b0; pre[1]=a1/b0; pre[2]=a2/b0; pre[3]=b1/b0; pre[4]=b2/b0;
            }
            double p2[10], b2a[10];
            for(int i=0;i<5;i++){p2[i]=p2[5+i]=pre[i]; b2a[i]=b2a[5+i]=post[i];}
            vDSP_biquadm_Setup sp=vDSP_biquadm_CreateSetup(p2,1,2), sb=vDSP_biquadm_CreateSetup(b2a,1,2);
            float mL[16], mR[16], oL[16], oR[16];
            const float *i1[2]={xL,xR}; float *o1[2]={mL,mR}; vDSP_biquadm(sp,i1,1,o1,1,16);
            const float *i2[2]={mL,mR}; float *o2[2]={oL,oR}; vDSP_biquadm(sb,i2,1,o2,1,16);
            int ex=0; double e=0;
            for(int k=0;k<6;k++){
                if(f2u(oL[k])==target[k]) ex++;
                double dk=(double)oL[k]-(double)u2f(target[k]); e+=dk*dk;
            }
            if (ex > best_ex || (ex == best_ex && e < best_e)) {
                best_ex = ex; best_e = e;
                if (ex >= 3 || e < 1e-17) {
                    printf("HIT inv=%d d=(%d,%d,%d,%d,%d) ex=%d/6 rms=%.2e | post=%08x %08x %08x %08x %08x | y1..5=%08x %08x %08x %08x %08x\n",
                           inv_m, d0, d1, d2, d3, d4, ex, sqrt(e/6),
                           p0[0]+d0, p0[1]+d1, p0[2]+d2, p0[3]+d3, p0[4]+d4,
                           f2u(oL[1]), f2u(oL[2]), f2u(oL[3]), f2u(oL[4]), f2u(oL[5]));
                }
            }
            vDSP_biquadm_DestroySetup(sp); vDSP_biquadm_DestroySetup(sb);
        }
    }
    printf("Done: best_ex=%d/6 best_rms=%.3e\n", best_ex, sqrt(best_e/6));
    return 0;
}
