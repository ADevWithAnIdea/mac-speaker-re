#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Remember: y[101] = b0_post * h_pre[1] + b1_post * h_pre[0]
 * where h_pre[0] = b0_pre, h_pre[1] = b1_pre - a1_pre * b0_pre.
 * Notice y[101] ONLY depends on (b0_post, b1_post, b0_pre, b1_pre, a1_pre)!
 * Even better: if pre = 1/post in float32 (5 params) OR double (5 params), there are only 5 params!
 * Let's first print the exact closest hits from step175 (with sf=1+1e-6 AND without sf)! */
int main(void) {
    /* Exact double 3-point at f=10000, dB=12, Q=1, sr=48000 */
    double w0 = 2.0 * M_PI * 10000.0 / 48000.0;
    double G  = pow(10.0, 12.0 / 20.0);
    double sig = w0 / 2.0;
    double a1 = -2.0 * exp(-sig) * cos(sqrt(w0*w0 - sig*sig));
    double a2 = exp(-2.0 * sig);
    double s32 = sqrt(3.0) * 0.5;
    double r1 = 1.0 + 0.5*a1 - 0.5*a2, i1 = s32*(a1 + a2);
    double r2 = 1.0 - 0.5*a1 - 0.5*a2, i2 = s32*(a1 - a2);
    double A1 = r1*r1 + i1*i1, A2 = r2*r2 + i2*i2;
    double w1 = M_PI/3.0, w2 = 2.0*M_PI/3.0;
    double d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
    double n1 = w0*w1*G, k1 = w0*w1, n2 = w0*w2*G, k2 = w0*w2;
    double h1_sq = (d1*d1 + n1*n1) / (d1*d1 + k1*k1);
    double h2_sq = (d2*d2 + n2*n2) / (d2*d2 + k2*k2);
    double s0 = 1.0 + a1 + a2;
    double M0 = s0*s0, M1 = A1*h1_sq, M2 = A2*h2_sq;
    double B1 = M0 - 2.0*M1 + 2.0*M2;
    double B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
    double sB1 = sqrt(B1);
    double W = 0.5*(s0 + sB1), b1 = 0.5*(s0 - sB1);
    double b0 = 0.5*(W + sqrt(W*W + B2)), b2 = W - b0;

    uint32_t p0[5] = {f2u((float)b0), f2u((float)b1), f2u((float)b2), f2u((float)a1), f2u((float)a2)};
    printf("3pt post hex: %08x %08x %08x %08x %08x\n", p0[0], p0[1], p0[2], p0[3], p0[4]);

    /* Fast filter on y[101] == 0x322925ba (+9.8457e-9)!
     * Wait: in vDSP_biquadm(bs=1), a 1-section biquad is simply float32 DF-II or TDF-II!
     * Let's test BOTH sf_mode=0 (no sf), sf_mode=1 (sf between pre and post), sf_mode=2 (sf before pre, inv after post)!
     * And test inv_mode=0 (pre = double 1/post), inv_mode=1 (pre = float 1/post)! */
    const uint32_t o_t[6] = {0x3f800000, 0x322925ba, 0x32841208, 0x32266ec0, 0x3222b65a, 0xb1f59da4};
    float sf = 1.0f + 1e-6f, inv_sf = 1.0f / sf;

    for (int sf_m = 0; sf_m < 3; sf_m++) {
      for (int inv_m = 0; inv_m < 2; inv_m++) {
        int hits = 0;
        /* Search +-3 ULP on all 5 coeffs of post (7^5 = 16,807 -> filter by fast TDF-II on n=0..1 first!) */
        for (int db0 = -3; db0 <= 3; db0++) {
          float fb0 = u2f(p0[0] + (uint32_t)db0);
          float pre_b0 = inv_m ? (1.0f / fb0) : (float)(1.0 / (double)fb0);
          for (int db1 = -3; db1 <= 3; db1++) {
            float fb1 = u2f(p0[1] + (uint32_t)db1);
            float pre_a1 = inv_m ? (fb1 / fb0) : (float)((double)fb1 / (double)fb0);
            for (int da1 = -3; da1 <= 3; da1++) {
              float fa1 = u2f(p0[3] + (uint32_t)da1);
              float pre_b1 = inv_m ? (fa1 / fb0) : (float)((double)fa1 / (double)fb0);
              /* Quick approximate y[101] check! */
              float m0 = pre_b0;
              float m1 = pre_b1 - pre_a1 * pre_b0;
              if (sf_m == 1) { m0 = (m0 * sf) * inv_sf; m1 = (m1 * sf) * inv_sf; }
              float y0 = fb0 * m0;
              float y1 = fb0 * m1 + fb1 * m0 - fa1 * y0;
              if (sf_m == 2) y1 = (y1 * sf) * inv_sf;
              if (fabsf(y1 - u2f(o_t[1])) > 1.5e-8f) continue;

              for (int db2 = -3; db2 <= 3; db2++) {
                float fb2 = u2f(p0[2] + (uint32_t)db2);
                float pre_a2 = inv_m ? (fb2 / fb0) : (float)((double)fb2 / (double)fb0);
                for (int da2 = -3; da2 <= 3; da2++) {
                  float fa2 = u2f(p0[4] + (uint32_t)da2);
                  float pre_b2 = inv_m ? (fa2 / fb0) : (float)((double)fa2 / (double)fb0);
                  double post2[10] = {fb0,fb1,fb2,fa1,fa2, fb0,fb1,fb2,fa1,fa2};
                  double pre2[10]  = {pre_b0,pre_b1,pre_b2,pre_a1,pre_a2, pre_b0,pre_b1,pre_b2,pre_a1,pre_a2};
                  vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(pre2, 1, 2);
                  vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(post2, 1, 2);
                  float xL[20]={0}, xR[20]={0}, mL[20]={0}, mR[20]={0}, oL[20]={0}, oR[20]={0};
                  xL[0] = (sf_m == 2) ? sf : 1.0f;
                  for (int p=0;p<16;p++) {
                      const float *i1p[2]={xL+p,xR+p}; float *o1p[2]={mL+p,mR+p};
                      vDSP_biquadm(sp,i1p,1,o1p,1,1);
                      if (sf_m == 1) mL[p] = (mL[p] * sf) * inv_sf;
                      const float *i2p[2]={mL+p,mR+p}; float *o2p[2]={oL+p,oR+p};
                      vDSP_biquadm(sb,i2p,1,o2p,1,1);
                      if (sf_m == 2) oL[p] *= inv_sf;
                  }
                  int ex = 0;
                  for (int k=0;k<6;k++) if (f2u(oL[k]) == o_t[k]) ex++;
                  if (ex >= 3 || (f2u(oL[1]) == o_t[1] && fabsf(oL[2] - u2f(o_t[2])) < 5e-9f)) {
                      printf("HIT sf=%d inv=%d d=(%+d,%+d,%+d,%+d,%+d) ex=%d: %08x %08x %08x %08x %08x | [11,12]=%08x %08x\n",
                             sf_m, inv_m, db0, db1, db2, da1, da2, ex,
                             f2u(oL[1]), f2u(oL[2]), f2u(oL[3]), f2u(oL[4]), f2u(oL[5]),
                             f2u(oL[11]), f2u(oL[12]));
                      hits++;
                  }
                  vDSP_biquadm_DestroySetup(sp); vDSP_biquadm_DestroySetup(sb);
                }
              }
            }
          }
        }
        printf("sf_m=%d inv_m=%d: %d hits\n", sf_m, inv_m, hits);
      }
    }
    return 0;
}
