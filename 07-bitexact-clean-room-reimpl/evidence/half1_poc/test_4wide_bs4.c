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

    // 1. vDSP_biquad on 4-sample blocks (both f32 and f64 coeffs)
    for (int mode = 0; mode < 2; mode++) {
        double c[5] = { mode==0 ? (double)b : (1.0 - rd), 0, 0, mode==0 ? (double)(-r) : -rd, 0 };
        vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(c, 1);
        float del[4] = {1, 1, 1, 1}, out[64];
        for (int blk = 0; blk < 64; blk += 4)
            vDSP_biquad(s, del, ramp + blk, 1, out + blk, 1, 4);
        int d = 0; for (int i=0;i<64;i++) if (bits(out[i]) != bits(ref[i])) d++;
        printf("vDSP_biquad(mode=%d) bs=4: diffs=%d/64\n", mode, d);
        vDSP_biquad_DestroySetup(s);
    }

    // 2. Test all 4-wide NEON 1-pole variants (starting from ref[4] on blocks 1..15 to isolate constant x=g1 first, AND full 0..63!)
    for (int pmode = 0; pmode < 2; pmode++) {
        float rp[4], c[4];
        if (pmode == 0) {
            rp[0]=r; for(int i=1;i<4;i++) rp[i]=rp[i-1]*r;
            c[0]=b;  for(int i=1;i<4;i++) c[i]=c[i-1]*r;
        } else {
            for(int i=0;i<4;i++) { rp[i]=(float)pow(rd, i+1); c[i]=(float)((1.0-rd)*pow(rd,i)); }
        }
        float r2 = rp[1];

        // A: 4-wide Hillis-Steele (b inside), FMA / non-FMA, both outer orders
        for (int mi = 0; mi < 2; mi++) {
            for (int mo = 0; mo < 3; mo++) {
                float out[64], yp = 1.0f;
                for (int blk = 0; blk < 64; blk += 4) {
                    float s[4], t[4];
                    for (int k=0;k<4;k++) s[k] = b * ramp[blk+k];
                    for (int k=0;k<4;k++) t[k] = k<1 ? s[k] : (mi ? fmaf(r, s[k-1], s[k]) : r*s[k-1]+s[k]);
                    for (int k=0;k<4;k++) s[k] = k<2 ? t[k] : (mi ? fmaf(r2, t[k-2], t[k]) : r2*t[k-2]+t[k]);
                    for (int k=0;k<4;k++) {
                        if (mo==0) out[blk+k] = rp[k]*yp + s[k];
                        else if (mo==1) out[blk+k] = fmaf(rp[k], yp, s[k]);
                        else out[blk+k] = fmaf(b, s[k]/b, rp[k]*yp); // skip
                    }
                    yp = out[blk+3];
                }
                if (mo < 2) {
                    int d=0; for(int i=0;i<64;i++) if(bits(out[i])!=bits(ref[i])) d++;
                    if (d < 20) printf("HIT HS4_in  p=%d mi=%d mo=%d: diffs=%d/64\n", pmode, mi, mo, d);
                }
            }
        }
        // B: 4-wide Sklansky (b inside & factored b)
        for (int fb = 0; fb < 2; fb++)
        for (int mi = 0; mi < 2; mi++)
        for (int mo = 0; mo < 3; mo++) {
            if (!fb && mo == 2) continue;
            float out[64], yp = 1.0f;
            for (int blk = 0; blk < 64; blk += 4) {
                float s[4];
                for (int k=0;k<4;k++) s[k] = fb ? ramp[blk+k] : b * ramp[blk+k];
                s[1] = mi ? fmaf(r, s[0], s[1]) : r*s[0] + s[1];
                s[3] = mi ? fmaf(r, s[2], s[3]) : r*s[2] + s[3];
                s[2] = mi ? fmaf(r, s[1], s[2]) : r*s[1] + s[2];
                s[3] = mi ? fmaf(r2, s[1], s[3]) : r2*s[1] + s[3];
                for (int k=0;k<4;k++) {
                    if (!fb) out[blk+k] = (mo==0) ? (rp[k]*yp + s[k]) : fmaf(rp[k], yp, s[k]);
                    else if (mo==0) out[blk+k] = rp[k]*yp + b*s[k];
                    else if (mo==1) out[blk+k] = fmaf(rp[k], yp, b*s[k]);
                    else out[blk+k] = fmaf(b, s[k], rp[k]*yp);
                }
                yp = out[blk+3];
            }
            int d=0; for(int i=0;i<64;i++) if(bits(out[i])!=bits(ref[i])) d++;
            if (d < 20) printf("HIT SKL4 fb=%d p=%d mi=%d mo=%d: diffs=%d/64\n", fb, pmode, mi, mo, d);
        }
        // C: 4-wide Toeplitz (fwd & rev, fma & nofma)
        for (int rev = 0; rev < 2; rev++)
        for (int mi = 0; mi < 2; mi++)
        for (int mo = 0; mo < 2; mo++) {
            float out[64], yp = 1.0f;
            for (int blk = 0; blk < 64; blk += 4) {
                for (int k=0;k<4;k++) {
                    float acc = 0.0f;
                    if (!rev) {
                        acc = rp[k]*yp;
                        for (int j=0;j<=k;j++) acc = mi ? fmaf(c[k-j], ramp[blk+j], acc) : acc + c[k-j]*ramp[blk+j];
                    } else {
                        acc = c[0]*ramp[blk+k];
                        for (int j=1;j<=k;j++) acc = mi ? fmaf(c[j], ramp[blk+k-j], acc) : acc + c[j]*ramp[blk+k-j];
                        acc = mo ? fmaf(rp[k], yp, acc) : acc + rp[k]*yp;
                    }
                    out[blk+k] = acc;
                }
                yp = out[blk+3];
            }
            int d=0; for(int i=0;i<64;i++) if(bits(out[i])!=bits(ref[i])) d++;
            if (d < 20) printf("HIT TOEP4 rev=%d p=%d mi=%d mo=%d: diffs=%d/64\n", rev, pmode, mi, mo, d);
        }
    }
    return 0;
}
