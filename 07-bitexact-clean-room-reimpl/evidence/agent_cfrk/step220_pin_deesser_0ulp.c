#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    /* Start from step219 hit d=(-1,-1,0,+1,-1) and search +-2 ULP on pre[0..4] and +-1 on post[2,4]! */
    uint32_t p0[5] = {0x40251ee4u, 0xbfc94309u, 0xbe35e2f6u, 0xbee14fd7u, 0x3e8a4959u};
    const uint32_t o_t[6] = {0x3f800000, 0x322925ba, 0x32841208, 0x32266ec0, 0x3222b65a, 0xb1f59da4};

    float fb0 = u2f(p0[0] - 1), fb1 = u2f(p0[1] - 1), fa1 = u2f(p0[3] + 1);
    float pre0[5] = {
        1.0f / fb0, fa1 / fb0, u2f(p0[4] - 1) / fb0, fb1 / fb0, u2f(p0[2]) / fb0
    };
    uint32_t q0[5]; for (int i=0;i<5;i++) q0[i] = f2u(pre0[i]);
    printf("Base post: %08x %08x %08x %08x %08x\n", f2u(fb0), f2u(fb1), p0[2], f2u(fa1), p0[4]-1);
    printf("Base pre : %08x %08x %08x %08x %08x\n", q0[0], q0[1], q0[2], q0[3], q0[4]);

    /* Sweep post[2] in -1..+3, post[4] in -2..+1, and pre[0..4] in -2..+2!
     * Wait: 5 * 4 * 5^5 = 62,500 -> filter by y[1] first so only ~1000 call vDSP_biquadm! */
    for (int db2 = -2; db2 <= 2; db2++)
    for (int da2 = -2; da2 <= 1; da2++) {
        float fb2 = u2f(p0[2] + (uint32_t)db2), fa2 = u2f(p0[4] + (uint32_t)da2);
        double post2[10] = {fb0,fb1,fb2,fa1,fa2, fb0,fb1,fb2,fa1,fa2};
        vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(post2, 1, 2);
        for (int e0 = -2; e0 <= 2; e0++)
        for (int e1 = -2; e1 <= 2; e1++)
        for (int e3 = -2; e3 <= 2; e3++) {
            float qb0 = u2f(q0[0]+(uint32_t)e0), qb1 = u2f(q0[1]+(uint32_t)e1), qa1 = u2f(q0[3]+(uint32_t)e3);
            float m0 = qb0, m1 = qb1 - qa1 * qb0;
            float y0 = fb0 * m0, y1 = fb0 * m1 + fb1 * m0 - fa1 * y0;
            if (fabsf(y1 - u2f(o_t[1])) > 2e-8f) continue;
            for (int e2 = -2; e2 <= 2; e2++)
            for (int e4 = -2; e4 <= 2; e4++) {
                float qb2 = u2f(q0[2]+(uint32_t)e2), qa2 = u2f(q0[4]+(uint32_t)e4);
                double pre2[10] = {qb0,qb1,qb2,qa1,qa2, qb0,qb1,qb2,qa1,qa2};
                vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(pre2, 1, 2);
                float xL[20]={0}, xR[20]={0}, mL[20]={0}, mR[20]={0}, oL[20]={0}, oR[20]={0};
                xL[0] = 1.0f;
                vDSP_biquadm_ResetState(sb);
                for (int p=0;p<16;p++) {
                    const float *i1p[2]={xL+p,xR+p}; float *o1p[2]={mL+p,mR+p};
                    vDSP_biquadm(sp,i1p,1,o1p,1,1);
                    const float *i2p[2]={mL+p,mR+p}; float *o2p[2]={oL+p,oR+p};
                    vDSP_biquadm(sb,i2p,1,o2p,1,1);
                }
                int ex = 0; for (int k=0;k<6;k++) if (f2u(oL[k])==o_t[k]) ex++;
                if (ex >= 4) {
                    /* Also check bs=2 [11,12]! */
                    float m2L[20]={0}, m2R[20]={0}, o2L[20]={0}, o2R[20]={0};
                    vDSP_biquadm_ResetState(sp); vDSP_biquadm_ResetState(sb);
                    for (int p=0;p<16;p+=2) {
                        const float *i1p[2]={xL+p,xR+p}; float *o1p[2]={m2L+p,m2R+p};
                        vDSP_biquadm(sp,i1p,1,o1p,1,2);
                        const float *i2p[2]={m2L+p,m2R+p}; float *o2p[2]={o2L+p,o2R+p};
                        vDSP_biquadm(sb,i2p,1,o2p,1,2);
                    }
                    printf("EX=%d dpost=(%d,%d) epre=(%d,%d,%d,%d,%d): %08x %08x %08x %08x %08x | bs1=%08x %08x bs2=%08x %08x\n",
                           ex, db2, da2, e0, e1, e2, e3, e4,
                           f2u(oL[1]), f2u(oL[2]), f2u(oL[3]), f2u(oL[4]), f2u(oL[5]),
                           f2u(oL[11]), f2u(oL[12]), f2u(o2L[11]), f2u(o2L[12]));
                }
                vDSP_biquadm_DestroySetup(sp);
            }
        }
        vDSP_biquadm_DestroySetup(sb);
    }
    return 0;
}
