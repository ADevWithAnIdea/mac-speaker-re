#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    float g1 = from_bits(0x3f004dcf);
    float r = expf(-1.0f / 80.0f);
    float b = 1.0f - r;
    float r2 = r * r, r3 = r2 * r, r4 = r2 * r2;
    float c0 = b, c1 = b*r, c2 = b*r2, c3 = b*r3;
    float c1m = b*r, c2m = c1m*r, c3m = c2m*r;

    printf("Target s0..s3: 0x3bcc0233, 0x3c4abdd7, 0x3c971d1b, 0x3cc83d1b\n");

    // Candidate 1: Toeplitz with c0..c3 = b*r^k (fma fwd)
    {
        float s0 = c0*g1;
        float s1 = fmaf(c1, g1, c0*g1);
        float s2 = fmaf(c2, g1, fmaf(c1, g1, c0*g1));
        float s3 = fmaf(c3, g1, fmaf(c2, g1, fmaf(c1, g1, c0*g1)));
        printf("Toep(b*r^k, fma rev): %#x, %#x, %#x, %#x\n", bits(s0), bits(s1), bits(s2), bits(s3));
    }
    // Candidate 2: Toeplitz with c_k = c_{k-1}*r (fma fwd)
    {
        float s0 = c0*g1;
        float s1 = fmaf(c0, g1, c1m*g1);
        float s2 = fmaf(c0, g1, fmaf(c1m, g1, c2m*g1));
        float s3 = fmaf(c0, g1, fmaf(c1m, g1, fmaf(c2m, g1, c3m*g1)));
        printf("Toep(c*r, fma fwd)  : %#x, %#x, %#x, %#x\n", bits(s0), bits(s1), bits(s2), bits(s3));
    }
    // Candidate 3: b * (x[k] + r*x[k-1] + ...) via Sklansky / Hillis-Steele on x, THEN multiply by b!
    {
        float x0=g1, x1=fmaf(r, g1, g1), x2=fmaf(r, x1, g1), x3=fmaf(r, x2, g1);
        printf("b * horner(fma)     : %#x, %#x, %#x, %#x\n", bits(b*x0), bits(b*x1), bits(b*x2), bits(b*x3));
        float h1=fmaf(r,g1,g1), h2=fmaf(r2,g1,h1), h3=fmaf(r2,h1,h1);
        printf("b * HS4(fma)        : %#x, %#x, %#x, %#x\n", bits(b*g1), bits(b*h1), bits(b*h2), bits(b*h3));
        float k1=fmaf(r,g1,g1), k2=fmaf(r,k1,g1), k3=fmaf(r2,k1,k1);
        printf("b * SKL4(fma)       : %#x, %#x, %#x, %#x\n", bits(b*g1), bits(b*k1), bits(b*k2), bits(b*k3));
    }
    // Candidate 4: x_s = b*x FIRST, then HS4 / SKL4 / Horner!
    {
        float bx = b * g1;
        float x1=fmaf(r,bx,bx), x2=fmaf(r,x1,bx), x3=fmaf(r,x2,bx);
        printf("horner(bx, fma)     : %#x, %#x, %#x, %#x\n", bits(bx), bits(x1), bits(x2), bits(x3));
        float h1=fmaf(r,bx,bx), h2=fmaf(r2,bx,h1), h3=fmaf(r2,h1,h1);
        printf("HS4(bx, fma)        : %#x, %#x, %#x, %#x\n", bits(bx), bits(h1), bits(h2), bits(h3));
    }
    // Candidate 5: non-FMA b*(horner / HS4 / SKL4)
    {
        float x1=r*g1+g1, x2=r*x1+g1, x3=r*x2+g1;
        printf("b * horner(nofma)   : %#x, %#x, %#x, %#x\n", bits(b*g1), bits(b*x1), bits(b*x2), bits(b*x3));
        float h1=r*g1+g1, h2=r2*g1+h1, h3=r2*h1+h1;
        printf("b * HS4(nofma)      : %#x, %#x, %#x, %#x\n", bits(b*g1), bits(b*h1), bits(b*h2), bits(b*h3));
    }

    // NOW TEST THE EXACT 4-WIDE FORMULA ON ALL 64 SAMPLES OF pg6_bs4_512.f32 (INCLUDING BLOCK 0 RAMP!)
    FILE *fp = fopen("pg6_bs4_512.f32", "rb");
    float raw[1024]; fread(raw, sizeof(float), 1024, fp); fclose(fp);
    float ref4[512]; for (int i=0;i<512;i++) ref4[i] = raw[i*2];

    float g0 = 1.0f, ramp4[512];
    vDSP_vgen(&g0, &g1, ramp4, 1, 4);
    for (int i=4;i<512;i++) ramp4[i] = g1;

    // Test both b*HS4(fma) and b*horner(fma) and b*SKL4(fma) with vec_y = fmaf([1,r,r2,r3], r*yp, s)!
    float pw4[4] = {1.0f, r, r2, r3};
    for (int m = 0; m < 3; m++) {
        float yp = 1.0f, out[512];
        for (int blk = 0; blk < 512; blk += 4) {
            float x0=ramp4[blk], x1=ramp4[blk+1], x2=ramp4[blk+2], x3=ramp4[blk+3];
            float s[4];
            if (m == 0) { // b * horner(fma)
                float v0=x0, v1=fmaf(r,v0,x1), v2=fmaf(r,v1,x2), v3=fmaf(r,v2,x3);
                s[0]=b*v0; s[1]=b*v1; s[2]=b*v2; s[3]=b*v3;
            } else if (m == 1) { // b * HS4(fma)
                float t0=x0, t1=fmaf(r,x0,x1), t2=fmaf(r,x1,x2), t3=fmaf(r,x2,x3);
                float v0=t0, v1=t1, v2=fmaf(r2,t0,t2), v3=fmaf(r2,t1,t3);
                s[0]=b*v0; s[1]=b*v1; s[2]=b*v2; s[3]=b*v3;
            } else { // b * SKL4(fma)
                float t1=fmaf(r,x0,x1), t3=fmaf(r,x2,x3);
                float v0=x0, v1=t1, v2=fmaf(r,t1,x2), v3=fmaf(r2,t1,t3);
                s[0]=b*v0; s[1]=b*v1; s[2]=b*v2; s[3]=b*v3;
            }
            float t0 = r * yp;
            out[blk+0] = t0 + s[0];
            out[blk+1] = fmaf(r,  t0, s[1]);
            out[blk+2] = fmaf(r2, t0, s[2]);
            out[blk+3] = fmaf(r3, t0, s[3]);
            yp = out[blk+3];
        }
        int d = 0, first = -1;
        for (int i=0;i<512;i++) if (bits(out[i]) != bits(ref4[i])) { d++; if (first<0) first=i; }
        printf("FULL bs=4 (512 samples) mode=%d: diffs=%d/512 (first=%d)\n", m, d, first);
    }

    // AND NOW TEST 8-WIDE: lo = fmaf([1,r,r2,r3], r*yp, s_lo), hi = fmaf([1,r,r2,r3], r*lo[3], s_hi) vs r4*t0!
    fp = fopen("pg6_bs8_512.f32", "rb");
    fread(raw, sizeof(float), 1024, fp); fclose(fp);
    float ref8[512]; for (int i=0;i<512;i++) ref8[i] = raw[i*2];
    float ramp8[512];
    vDSP_vgen(&g0, &g1, ramp8, 1, 8);
    for (int i=8;i<512;i++) ramp8[i] = g1;

    float r5=r4*r, r6=r4*r2, r7=r4*r3;
    for (int variant = 0; variant < 4; variant++) {
        float yp = 1.0f, out[512];
        for (int blk = 0; blk < 512; blk += 8) {
            float x[8]; for(int k=0;k<8;k++) x[k]=ramp8[blk+k];
            // HS8(fma)
            float t[8], u[8], v[8];
            for(int k=0;k<8;k++) t[k] = k<1 ? x[k] : fmaf(r,  x[k-1], x[k]);
            for(int k=0;k<8;k++) u[k] = k<2 ? t[k] : fmaf(r2, t[k-2], t[k]);
            for(int k=0;k<8;k++) v[k] = k<4 ? u[k] : fmaf(r4, u[k-4], u[k]);
            float s[8]; for(int k=0;k<8;k++) s[k] = b * v[k];
            float t0 = r * yp;
            if (variant == 0) { // all 8 from t0 with [1,r,r2,r3,r4,r5,r6,r7]
                float pw[8] = {1, r, r2, r3, r4, r5, r6, r7};
                out[blk+0] = t0 + s[0];
                for(int k=1;k<8;k++) out[blk+k] = fmaf(pw[k], t0, s[k]);
            } else if (variant == 1) { // lo from t0, hi from t4 = r4*t0 with [1,r,r2,r3]
                float t4 = r4 * t0;
                out[blk+0] = t0 + s[0];
                out[blk+1] = fmaf(r,  t0, s[1]);
                out[blk+2] = fmaf(r2, t0, s[2]);
                out[blk+3] = fmaf(r3, t0, s[3]);
                out[blk+4] = t4 + s[4];
                out[blk+5] = fmaf(r,  t4, s[5]);
                out[blk+6] = fmaf(r2, t4, s[6]);
                out[blk+7] = fmaf(r3, t4, s[7]);
            } else if (variant == 2) { // 2x4 independent!
                float s4[4] = {b*u[0], b*u[1], b*u[2], b*u[3]};
                out[blk+0] = t0 + s4[0];
                out[blk+1] = fmaf(r,  t0, s4[1]);
                out[blk+2] = fmaf(r2, t0, s4[2]);
                out[blk+3] = fmaf(r3, t0, s4[3]);
                float t4 = r * out[blk+3];
                float th0=x[4], th1=fmaf(r,x[4],x[5]), th2=fmaf(r,x[5],x[6]), th3=fmaf(r,x[6],x[7]);
                float sh[4] = {b*th0, b*th1, b*fmaf(r2,th0,th2), b*fmaf(r2,th1,th3)};
                out[blk+4] = t4 + sh[0];
                out[blk+5] = fmaf(r,  t4, sh[1]);
                out[blk+6] = fmaf(r2, t4, sh[2]);
                out[blk+7] = fmaf(r3, t4, sh[3]);
            } else { // SKL8 from t0 with t4=r4*t0
                float q[8]; for(int k=0;k<8;k++) q[k]=x[k];
                q[1]=fmaf(r,q[0],q[1]); q[3]=fmaf(r,q[2],q[3]); q[5]=fmaf(r,q[4],q[5]); q[7]=fmaf(r,q[6],q[7]);
                q[2]=fmaf(r,q[1],q[2]); q[3]=fmaf(r2,q[1],q[3]); q[6]=fmaf(r,q[5],q[6]); q[7]=fmaf(r2,q[5],q[7]);
                q[4]=fmaf(r,q[3],q[4]); q[5]=fmaf(r2,q[3],q[5]); q[6]=fmaf(r3,q[3],q[6]); q[7]=fmaf(r4,q[3],q[7]);
                float sq[8]; for(int k=0;k<8;k++) sq[k]=b*q[k];
                float t4 = r4 * t0;
                out[blk+0] = t0 + sq[0];
                out[blk+1] = fmaf(r,  t0, sq[1]);
                out[blk+2] = fmaf(r2, t0, sq[2]);
                out[blk+3] = fmaf(r3, t0, sq[3]);
                out[blk+4] = t4 + sq[4];
                out[blk+5] = fmaf(r,  t4, sq[5]);
                out[blk+6] = fmaf(r2, t4, sq[6]);
                out[blk+7] = fmaf(r3, t4, sq[7]);
            }
            yp = out[blk+7];
        }
        int d = 0, first = -1;
        for (int i=0;i<512;i++) if (bits(out[i]) != bits(ref8[i])) { d++; if (first<0) first=i; }
        printf("FULL bs=8 (512 samples) variant=%d: diffs=%d/512 (first=%d)\n", variant, d, first);
    }
    return 0;
}
