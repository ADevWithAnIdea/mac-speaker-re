#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    FILE *fp = fopen("pg6_bs4.f32", "rb");
    float raw[128]; fread(raw, sizeof(float), 128, fp); fclose(fp);
    float ref[64]; for (int i=0;i<64;i++) ref[i] = raw[i*2];

    float g0 = 1.0f, g1 = from_bits(0x3f004dcf);
    float ramp[64];
    vDSP_vgen(&g0, &g1, ramp, 1, 4);
    for (int i = 4; i < 64; i++) ramp[i] = g1;

    float r = expf(-1.0f / 80.0f);
    double rd = exp(-1.0 / 80.0);
    float b = 1.0f - r;

    // Test 1: Reset yp = ref[blk-1] at EVERY 4-sample block (teacher-forced!) to measure EXACT 1-block error!
    printf("=== Teacher-forced 4-sample block error (blocks 1..15, const x=g1) ===\n");
    for (int pmode = 0; pmode < 2; pmode++) {
        float rp[4], c[4];
        if (pmode == 0) {
            rp[0]=r; for(int i=1;i<4;i++) rp[i]=rp[i-1]*r;
            c[0]=b;  for(int i=1;i<4;i++) c[i]=c[i-1]*r;
        } else {
            for(int i=0;i<4;i++) { rp[i]=(float)pow(rd, i+1); c[i]=(float)((1.0-rd)*pow(rd,i)); }
        }
        // Check:
        // (1) f64 scalar
        // (2) f32 TOEP4 rev=0 fma
        // (3) f32 TOEP4 rev=1 fma
        // (4) f32 HS4_in fma
        // (5) f32 SKL4_in fma
        // (6) f32 y[k] = fmaf(rp[k], yp, (1-rp[k])*g1)
        // (7) vDSP_biquad (f32)
        // (8) vDSP_deq22 (f32)
        int d_f64=0, d_t0=0, d_t1=0, d_hs=0, d_sk=0, d_cl=0, d_bq=0, d_dq=0;
        double cb[5] = { b, 0, 0, -r, 0 };
        vDSP_biquad_Setup sbq = vDSP_biquad_CreateSetup(cb, 1);
        float fdq[5] = { b, 0, 0, -r, 0 };

        for (int blk = 4; blk < 64; blk += 4) {
            float yp = ref[blk - 1];
            // f64
            double st = (double)yp;
            for (int k=0;k<4;k++) { st = (1.0-rd)*(double)g1 + rd*st; if (bits((float)st) != bits(ref[blk+k])) d_f64++; }
            // t0
            for (int k=0;k<4;k++) {
                float acc = rp[k]*yp;
                for (int j=0;j<=k;j++) acc = fmaf(c[k-j], g1, acc);
                if (bits(acc) != bits(ref[blk+k])) d_t0++;
            }
            // t1
            for (int k=0;k<4;k++) {
                float acc = c[0]*g1;
                for (int j=1;j<=k;j++) acc = fmaf(c[j], g1, acc);
                acc = fmaf(rp[k], yp, acc);
                if (bits(acc) != bits(ref[blk+k])) d_t1++;
            }
            // hs
            {
                float s[4], t[4];
                for(int k=0;k<4;k++) s[k]=b*g1;
                for(int k=0;k<4;k++) t[k]=k<1?s[k]:fmaf(r,s[k-1],s[k]);
                for(int k=0;k<4;k++) s[k]=k<2?t[k]:fmaf(rp[1],t[k-2],t[k]);
                for(int k=0;k<4;k++) if (bits(fmaf(rp[k], yp, s[k])) != bits(ref[blk+k])) d_hs++;
            }
            // skl
            {
                float s[4];
                for(int k=0;k<4;k++) s[k]=b*g1;
                s[1]=fmaf(r,s[0],s[1]); s[3]=fmaf(r,s[2],s[3]);
                s[2]=fmaf(r,s[1],s[2]); s[3]=fmaf(rp[1],s[1],s[3]);
                for(int k=0;k<4;k++) if (bits(fmaf(rp[k], yp, s[k])) != bits(ref[blk+k])) d_sk++;
            }
            // cl
            for (int k=0;k<4;k++) {
                float y = fmaf(rp[k], yp, (1.0f - rp[k])*g1);
                if (bits(y) != bits(ref[blk+k])) d_cl++;
            }
            // bq
            {
                float del[4] = {g1, g1, yp, yp};
                float xin[4] = {g1, g1, g1, g1}, yout[4];
                vDSP_biquad(sbq, del, xin, 1, yout, 1, 4);
                for(int k=0;k<4;k++) if (bits(yout[k]) != bits(ref[blk+k])) d_bq++;
            }
            // dq
            {
                float xin[6] = {g1, g1, g1, g1, g1, g1}, yout[6] = {yp, yp, 0,0,0,0};
                vDSP_deq22(xin, 1, fdq, yout, 1, 4);
                for(int k=0;k<4;k++) if (bits(yout[k+2]) != bits(ref[blk+k])) d_dq++;
            }
        }
        vDSP_biquad_DestroySetup(sbq);
        printf("pmode=%d: f64=%2d t0=%2d t1=%2d hs=%2d sk=%2d cl=%2d bq=%2d dq=%2d (out of 60)\n",
               pmode, d_f64, d_t0, d_t1, d_hs, d_sk, d_cl, d_bq, d_dq);
    }
    return 0;
}
