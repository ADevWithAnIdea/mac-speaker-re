#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static void check_4(const char *name, void (*fn)(const float*, float*, float, float, float, int)) {
    float gs[4] = {1.0f, 0.1734115183f, 0.09683485329f, 0.05137867481f};
    int tgt[4][16] = {
        {0,0,0,0,0,0,-1,0, 0,0,0,0,0,0,-1,0},
        {0,0,0,0,0,0,-1,-1, -1,-1,-1,-1,-1,-1,-2,-2},
        {0,0,0,0,0,0,0,-1, -1,-1,-1,-1,-1,-1,-1,-2},
        {0,0,0,1,0,0,0,0, 0,0,0,1,0,0,0,0}
    };
    float r = expf(-1.0f / 80.0f);
    float b = 1.0f - r;
    int score = 0;
    int got[4][16];
    for (int gi = 0; gi < 4; gi++) {
        float x[16], y[16];
        for (int i = 0; i < 16; i++) x[i] = gs[gi];
        fn(x, y, gs[gi], b, r, 16);
        uint32_t ug = bits(gs[gi]);
        for (int k = 0; k < 16; k++) {
            got[gi][k] = (int)bits(y[k]) - (int)ug;
            if (got[gi][k] == tgt[gi][k]) score++;
        }
    }
    printf("%-28s: %2d/64 | g1=[", name, score);
    for (int k=0;k<8;k++) printf("%+d%s", got[0][k], k<7?",":"");
    printf("] g05=[");
    for (int k=0;k<8;k++) printf("%+d%s", got[1][k], k<7?",":"");
    printf("] g25=[");
    for (int k=0;k<8;k++) printf("%+d%s", got[3][k], k<7?",":"");
    printf("]\n");
}

// 1. vDSP_deq22
static void fn_deq22(const float *in, float *out, float y0, float b, float r, int n) {
    float x[32], y[32], f[5] = {b, 0, 0, -r, 0};
    x[0]=x[1]=y0; y[0]=y[1]=y0;
    memcpy(x+2, in, n*sizeof(float));
    vDSP_deq22(x, 1, f, y, 1, n);
    memcpy(out, y+2, n*sizeof(float));
}

// 2. Direct Toeplitz FMA: y[k] = r^(k+1)*yp + sum_{j=0..k} (b*r^(k-j))*x[j] (j=0..k)
static void fn_toep_fwd_fma(const float *in, float *out, float yp, float b, float r, int n) {
    float rp[8]; rp[0]=r; for(int i=1;i<8;i++) rp[i]=rp[i-1]*r;
    float c[8]; c[0]=b; for(int i=1;i<8;i++) c[i]=c[i-1]*r;
    for (int blk = 0; blk < n; blk += 8) {
        for (int k = 0; k < 8; k++) {
            float acc = rp[k] * yp;
            for (int j = 0; j <= k; j++) acc = fmaf(c[k-j], in[blk+j], acc);
            out[blk+k] = acc;
        }
        yp = out[blk+7];
    }
}

// 3. Direct Toeplitz FMA reverse: acc = c[0]*x[k] + c[1]*x[k-1] + ... + rp[k]*yp
static void fn_toep_rev_fma(const float *in, float *out, float yp, float b, float r, int n) {
    float rp[8]; rp[0]=r; for(int i=1;i<8;i++) rp[i]=rp[i-1]*r;
    float c[8]; c[0]=b; for(int i=1;i<8;i++) c[i]=c[i-1]*r;
    for (int blk = 0; blk < n; blk += 8) {
        for (int k = 0; k < 8; k++) {
            float acc = c[0] * in[blk+k];
            for (int j = 1; j <= k; j++) acc = fmaf(c[j], in[blk+k-j], acc);
            acc = fmaf(rp[k], yp, acc);
            out[blk+k] = acc;
        }
        yp = out[blk+7];
    }
}

// 4. Direct Toeplitz non-FMA (sum first, then + rp[k]*yp)
static void fn_toep_nofma(const float *in, float *out, float yp, float b, float r, int n) {
    float rp[8]; rp[0]=r; for(int i=1;i<8;i++) rp[i]=rp[i-1]*r;
    float c[8]; c[0]=b; for(int i=1;i<8;i++) c[i]=c[i-1]*r;
    for (int blk = 0; blk < n; blk += 8) {
        for (int k = 0; k < 8; k++) {
            float acc = 0.0f;
            for (int j = 0; j <= k; j++) acc = acc + c[k-j] * in[blk+j];
            out[blk+k] = acc + rp[k] * yp;
        }
        yp = out[blk+7];
    }
}

// 5. Horner / nested FMA on x: ((b*x0*r + b*x1)*r + ...) vs b*(x[k] + r*(x[k-1]+...))
static void fn_horner_fma(const float *in, float *out, float yp, float b, float r, int n) {
    float rp[8]; rp[0]=r; for(int i=1;i<8;i++) rp[i]=rp[i-1]*r;
    for (int blk = 0; blk < n; blk += 8) {
        float acc = 0.0f;
        for (int k = 0; k < 8; k++) {
            acc = fmaf(r, acc, b * in[blk+k]);
            out[blk+k] = fmaf(rp[k], yp, acc);
        }
        yp = out[blk+7];
    }
}

// 6. Two-stage 4-wide NEON: 4-wide HS on lo, 4-wide HS on hi, then propagate!
static void fn_2x4_fma(const float *in, float *out, float yp, float b, float r, int n) {
    float r2 = r*r, r3 = r2*r, r4 = r2*r2;
    float rp4[4] = {r, r2, r3, r4};
    for (int blk = 0; blk < n; blk += 8) {
        float s[8];
        for (int k=0;k<8;k++) s[k] = b * in[blk+k];
        // pair
        s[1]=fmaf(r,s[0],s[1]); s[3]=fmaf(r,s[2],s[3]); s[5]=fmaf(r,s[4],s[5]); s[7]=fmaf(r,s[6],s[7]);
        // quad
        s[2]=fmaf(r2,s[0],s[2]); s[3]=fmaf(r2,s[1],s[3]); s[6]=fmaf(r2,s[4],s[6]); s[7]=fmaf(r2,s[5],s[7]);
        // add yp to lo
        for (int k=0;k<4;k++) out[blk+k] = fmaf(rp4[k], yp, s[k]);
        float mid = out[blk+3];
        for (int k=0;k<4;k++) out[blk+4+k] = fmaf(rp4[k], mid, s[4+k]);
        yp = out[blk+7];
    }
}

// 7. vDSP_deq22 bs=7 vs bs=8 check!
int main(void) {
    // Check vDSP_deq22 bs=7 vs bs=8 on g=1.0
    float r = expf(-1.0f / 80.0f), b = 1.0f - r;
    float f[5] = {b, 0, 0, -r, 0};
    for (int bs = 6; bs <= 9; bs++) {
        float x[32], y[32]; for(int i=0;i<32;i++) x[i]=y[i]=1.0f;
        vDSP_deq22(x, 1, f, y, 1, bs);
        printf("vDSP_deq22 bs=%d g=1: ", bs);
        for (int k=0;k<bs;k++) printf("%+d ", (int)bits(y[k+2])-(int)bits(1.0f));
        printf("\n");
    }
    check_4("vDSP_deq22", fn_deq22);
    check_4("toep_fwd_fma", fn_toep_fwd_fma);
    check_4("toep_rev_fma", fn_toep_rev_fma);
    check_4("toep_nofma", fn_toep_nofma);
    check_4("horner_fma", fn_horner_fma);
    check_4("2x4_fma", fn_2x4_fma);
    return 0;
}
