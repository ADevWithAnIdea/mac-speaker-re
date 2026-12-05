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
    printf("%-30s: %2d/64 | g1=[", name, score);
    for (int k=0;k<8;k++) printf("%+d%s", got[0][k], k<7?",":"");
    printf("] g05=[");
    for (int k=0;k<8;k++) printf("%+d%s", got[1][k], k<7?",":"");
    printf("] g25=[");
    for (int k=0;k<8;k++) printf("%+d%s", got[3][k], k<7?",":"");
    printf("]\n");
}

// A. Factor b out: s = x[k] + r*x[k-1] + ..., y[k] = fmaf(rp[k], yp, b * s)
static void fn_factb_fma(const float *in, float *out, float yp, float b, float r, int n) {
    float rp[8]; rp[0]=r; for(int i=1;i<8;i++) rp[i]=rp[i-1]*r;
    for (int blk = 0; blk < n; blk += 8) {
        float acc = 0.0f;
        for (int k = 0; k < 8; k++) {
            acc = fmaf(r, acc, in[blk+k]);
            out[blk+k] = fmaf(rp[k], yp, b * acc);
        }
        yp = out[blk+7];
    }
}

// B. Factor b out, non-FMA: acc = r*acc + in[k]; out[k] = rp[k]*yp + b*acc
static void fn_factb_nofma(const float *in, float *out, float yp, float b, float r, int n) {
    float rp[8]; rp[0]=r; for(int i=1;i<8;i++) rp[i]=rp[i-1]*r;
    for (int blk = 0; blk < n; blk += 8) {
        float acc = 0.0f;
        for (int k = 0; k < 8; k++) {
            acc = r * acc + in[blk+k];
            out[blk+k] = rp[k] * yp + b * acc;
        }
        yp = out[blk+7];
    }
}

// C. Factor b out with Hillis-Steele 8-wide FMA!
static void fn_hs8_factb_fma(const float *in, float *out, float yp, float b, float r, int n) {
    float r2=r*r, r4=r2*r2;
    float rp[8]; rp[0]=r; for(int i=1;i<8;i++) rp[i]=rp[i-1]*r;
    for (int blk = 0; blk < n; blk += 8) {
        float s[8], t[8];
        for (int k=0;k<8;k++) s[k] = in[blk+k];
        for (int k=0;k<8;k++) t[k] = k<1 ? s[k] : fmaf(r,  s[k-1], s[k]);
        for (int k=0;k<8;k++) s[k] = k<2 ? t[k] : fmaf(r2, t[k-2], t[k]);
        for (int k=0;k<8;k++) t[k] = k<4 ? s[k] : fmaf(r4, s[k-4], s[k]);
        for (int k=0;k<8;k++) out[blk+k] = fmaf(rp[k], yp, b * t[k]);
        yp = out[blk+7];
    }
}

// D. Fixed Sklansky 8-wide (b inside) FMA!
// stage 1: (0->1), (2->3), (4->5), (6->7) with r
// stage 2: (1->2,3), (5->6,7) with r, r^2
// stage 3: (3->4,5,6,7) with r, r^2, r^3, r^4
static void fn_sklansky8_fma(const float *in, float *out, float yp, float b, float r, int n) {
    float r2=r*r, r3=r2*r, r4=r2*r2;
    float rp[8]; rp[0]=r; for(int i=1;i<8;i++) rp[i]=rp[i-1]*r;
    for (int blk = 0; blk < n; blk += 8) {
        float s[8];
        for (int k=0;k<8;k++) s[k] = b * in[blk+k];
        s[1]=fmaf(r, s[0], s[1]); s[3]=fmaf(r, s[2], s[3]); s[5]=fmaf(r, s[4], s[5]); s[7]=fmaf(r, s[6], s[7]);
        s[2]=fmaf(r, s[1], s[2]); s[3]=fmaf(r2, s[1], s[3]); s[6]=fmaf(r, s[5], s[6]); s[7]=fmaf(r2, s[5], s[7]);
        s[4]=fmaf(r, s[3], s[4]); s[5]=fmaf(r2, s[3], s[5]); s[6]=fmaf(r3, s[3], s[6]); s[7]=fmaf(r4, s[3], s[7]);
        for (int k=0;k<8;k++) out[blk+k] = fmaf(rp[k], yp, s[k]);
        yp = out[blk+7];
    }
}

// E. Sklansky 8-wide, b factored out!
static void fn_sklansky8_factb_fma(const float *in, float *out, float yp, float b, float r, int n) {
    float r2=r*r, r3=r2*r, r4=r2*r2;
    float rp[8]; rp[0]=r; for(int i=1;i<8;i++) rp[i]=rp[i-1]*r;
    for (int blk = 0; blk < n; blk += 8) {
        float s[8];
        for (int k=0;k<8;k++) s[k] = in[blk+k];
        s[1]=fmaf(r, s[0], s[1]); s[3]=fmaf(r, s[2], s[3]); s[5]=fmaf(r, s[4], s[5]); s[7]=fmaf(r, s[6], s[7]);
        s[2]=fmaf(r, s[1], s[2]); s[3]=fmaf(r2, s[1], s[3]); s[6]=fmaf(r, s[5], s[6]); s[7]=fmaf(r2, s[5], s[7]);
        s[4]=fmaf(r, s[3], s[4]); s[5]=fmaf(r2, s[3], s[5]); s[6]=fmaf(r3, s[3], s[6]); s[7]=fmaf(r4, s[3], s[7]);
        for (int k=0;k<8;k++) out[blk+k] = fmaf(rp[k], yp, b * s[k]);
        yp = out[blk+7];
    }
}

// F. Sklansky 8-wide, non-FMA, b inside
static void fn_sklansky8_nofma(const float *in, float *out, float yp, float b, float r, int n) {
    float r2=r*r, r3=r2*r, r4=r2*r2;
    float rp[8]; rp[0]=r; for(int i=1;i<8;i++) rp[i]=rp[i-1]*r;
    for (int blk = 0; blk < n; blk += 8) {
        float s[8];
        for (int k=0;k<8;k++) s[k] = b * in[blk+k];
        s[1]=r*s[0]+s[1]; s[3]=r*s[2]+s[3]; s[5]=r*s[4]+s[5]; s[7]=r*s[6]+s[7];
        s[2]=r*s[1]+s[2]; s[3]=r2*s[1]+s[3]; s[6]=r*s[5]+s[6]; s[7]=r2*s[5]+s[7];
        s[4]=r*s[3]+s[4]; s[5]=r2*s[3]+s[5]; s[6]=r3*s[3]+s[6]; s[7]=r4*s[3]+s[7];
        for (int k=0;k<8;k++) out[blk+k] = rp[k]*yp + s[k];
        yp = out[blk+7];
    }
}

// G. Sklansky 8-wide, non-FMA, b factored out
static void fn_sklansky8_factb_nofma(const float *in, float *out, float yp, float b, float r, int n) {
    float r2=r*r, r3=r2*r, r4=r2*r2;
    float rp[8]; rp[0]=r; for(int i=1;i<8;i++) rp[i]=rp[i-1]*r;
    for (int blk = 0; blk < n; blk += 8) {
        float s[8];
        for (int k=0;k<8;k++) s[k] = in[blk+k];
        s[1]=r*s[0]+s[1]; s[3]=r*s[2]+s[3]; s[5]=r*s[4]+s[5]; s[7]=r*s[6]+s[7];
        s[2]=r*s[1]+s[2]; s[3]=r2*s[1]+s[3]; s[6]=r*s[5]+s[6]; s[7]=r2*s[5]+s[7];
        s[4]=r*s[3]+s[4]; s[5]=r2*s[3]+s[5]; s[6]=r3*s[3]+s[6]; s[7]=r4*s[3]+s[7];
        for (int k=0;k<8;k++) out[blk+k] = rp[k]*yp + b*s[k];
        yp = out[blk+7];
    }
}

// H. 2x4 Sklansky (lo 4, add yp, then hi 4, add out[3])
static void fn_2x4_skl_fma(const float *in, float *out, float yp, float b, float r, int n) {
    float r2=r*r, r3=r2*r, r4=r2*r2;
    float rp4[4] = {r, r2, r3, r4};
    for (int blk = 0; blk < n; blk += 8) {
        float s[8];
        for (int k=0;k<8;k++) s[k] = b * in[blk+k];
        s[1]=fmaf(r, s[0], s[1]); s[3]=fmaf(r, s[2], s[3]); s[5]=fmaf(r, s[4], s[5]); s[7]=fmaf(r, s[6], s[7]);
        s[2]=fmaf(r, s[1], s[2]); s[3]=fmaf(r2, s[1], s[3]); s[6]=fmaf(r, s[5], s[6]); s[7]=fmaf(r2, s[5], s[7]);
        for (int k=0;k<4;k++) out[blk+k] = fmaf(rp4[k], yp, s[k]);
        float mid = out[blk+3];
        for (int k=0;k<4;k++) out[blk+4+k] = fmaf(rp4[k], mid, s[4+k]);
        yp = out[blk+7];
    }
}

// I. 2x4 Sklansky, b factored out, fmaf(b, s[k], rp4[k]*yp)
static void fn_2x4_skl_factb_fma(const float *in, float *out, float yp, float b, float r, int n) {
    float r2=r*r, r3=r2*r, r4=r2*r2;
    float rp4[4] = {r, r2, r3, r4};
    for (int blk = 0; blk < n; blk += 8) {
        float s[8];
        for (int k=0;k<8;k++) s[k] = in[blk+k];
        s[1]=fmaf(r, s[0], s[1]); s[3]=fmaf(r, s[2], s[3]); s[5]=fmaf(r, s[4], s[5]); s[7]=fmaf(r, s[6], s[7]);
        s[2]=fmaf(r, s[1], s[2]); s[3]=fmaf(r2, s[1], s[3]); s[6]=fmaf(r, s[5], s[6]); s[7]=fmaf(r2, s[5], s[7]);
        for (int k=0;k<4;k++) out[blk+k] = fmaf(b, s[k], rp4[k]*yp);
        float mid = out[blk+3];
        for (int k=0;k<4;k++) out[blk+4+k] = fmaf(b, s[4+k], rp4[k]*mid);
        yp = out[blk+7];
    }
}

int main(void) {
    // Check vDSP_biquad bs=6..9 on Butterworth 2nd order to see its exact vector width!
    double fc=50.0, fs=48000.0, k=tan(M_PI*fc/fs), norm=1.0/(1.0+M_SQRT2*k+k*k);
    double c[5] = {k*k*norm, 2*k*k*norm, k*k*norm, 2*(k*k-1)*norm, (1-M_SQRT2*k+k*k)*norm};
    vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(c, 1);
    for (int bs = 6; bs <= 9; bs++) {
        float x[16], y[16], del[4]={1,1,1,1};
        for(int i=0;i<16;i++) x[i]=1.0f;
        vDSP_biquad(s, del, x, 1, y, 1, bs);
        printf("vDSP_biquad(2nd) bs=%d: ", bs);
        for(int i=0;i<bs;i++) printf("%+d ", (int)bits(y[i])-(int)bits(1.0f));
        printf("\n");
    }
    vDSP_biquad_DestroySetup(s);

    check_4("factb_fma", fn_factb_fma);
    check_4("factb_nofma", fn_factb_nofma);
    check_4("hs8_factb_fma", fn_hs8_factb_fma);
    check_4("sklansky8_fma", fn_sklansky8_fma);
    check_4("sklansky8_factb_fma", fn_sklansky8_factb_fma);
    check_4("sklansky8_nofma", fn_sklansky8_nofma);
    check_4("sklansky8_factb_nofma", fn_sklansky8_factb_nofma);
    check_4("2x4_skl_fma", fn_2x4_skl_fma);
    check_4("2x4_skl_factb_fma", fn_2x4_skl_factb_fma);
    return 0;
}
