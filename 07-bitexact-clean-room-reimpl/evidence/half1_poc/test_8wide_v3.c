#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

// Wait: let's also probe AUVolumeTaper's EXACT 8-sample impulse matrix!
// If we run bs=8 with PreGain=-6.0? No, wait: with mvsc=1.0, input to smoother is constant!
// Can we test ALL combinations of:
//  - how powers r^1..r^8 and b*r^k are computed (f32 mul vs f64 pow->f32)
//  - Hillis-Steele / Sklansky / Direct Toeplitz / 2x4 / 4x2
//  - FMA operand order: (a*b + c) vs (c + a*b) vs non-FMA!

static const float gs[4] = {1.0f, 0.1734115183f, 0.09683485329f, 0.05137867481f};
static const int tgt[4][16] = {
    {0,0,0,0,0,0,-1,0, 0,0,0,0,0,0,-1,0},
    {0,0,0,0,0,0,-1,-1, -1,-1,-1,-1,-1,-1,-2,-2},
    {0,0,0,0,0,0,0,-1, -1,-1,-1,-1,-1,-1,-1,-2},
    {0,0,0,1,0,0,0,0, 0,0,0,1,0,0,0,0}
};

static inline float mac(float a, float b, float c, int mode) {
    if (mode == 0) return a * b + c;           // no FMA
    if (mode == 1) return fmaf(a, b, c);       // fma(a, b, c)
    return a * b + c;
}

static void eval_score(const char *tag, float y_all[4][16]) {
    int score = 0;
    for (int gi = 0; gi < 4; gi++) {
        uint32_t ug = bits(gs[gi]);
        for (int k = 0; k < 16; k++)
            if ((int)bits(y_all[gi][k]) - (int)ug == tgt[gi][k]) score++;
    }
    if (score >= 48) {
        printf("SCORE %2d/64 [%s]: g1=[", score, tag);
        for (int k=0;k<8;k++) printf("%+d%s", (int)bits(y_all[0][k])-(int)bits(gs[0]), k<7?",":"");
        printf("] g05=[");
        for (int k=0;k<8;k++) printf("%+d%s", (int)bits(y_all[1][k])-(int)bits(gs[1]), k<7?",":"");
        printf("] g37=[");
        for (int k=0;k<8;k++) printf("%+d%s", (int)bits(y_all[2][k])-(int)bits(gs[2]), k<7?",":"");
        printf("] g25=[");
        for (int k=0;k<8;k++) printf("%+d%s", (int)bits(y_all[3][k])-(int)bits(gs[3]), k<7?",":"");
        printf("]\n");
    }
}

int main(void) {
    float r = expf(-1.0f / 80.0f);
    double rd = exp(-1.0 / 80.0);
    float b = 1.0f - r;

    for (int pmode = 0; pmode < 3; pmode++) {
        float rp[8], c[8];
        if (pmode == 0) { // f32 repeated mul
            rp[0] = r; for (int i=1;i<8;i++) rp[i] = rp[i-1]*r;
            c[0] = b;  for (int i=1;i<8;i++) c[i] = c[i-1]*r;
        } else if (pmode == 1) { // f64 pow -> f32
            for (int i=0;i<8;i++) { rp[i] = (float)pow(rd, i+1); c[i] = (float)((1.0-rd)*pow(rd, i)); }
        } else { // f32 rp, c[i] = b * rp[i-1]
            rp[0] = r; for (int i=1;i<8;i++) rp[i] = rp[i-1]*r;
            c[0] = b;  for (int i=1;i<8;i++) c[i] = b * rp[i-1];
        }
        float r2 = rp[1], r3 = rp[2], r4 = rp[3];

        for (int m_inner = 0; m_inner < 2; m_inner++) {
            for (int m_outer = 0; m_outer < 3; m_outer++) {
                // m_outer: 0=no-FMA, 1=fma(rp, yp, s), 2=fma(b, s, rp*yp) [when factored]
                // 1) Sklansky 8, factored b
                {
                    float ya[4][16];
                    for (int gi=0; gi<4; gi++) {
                        float g = gs[gi], yp = g;
                        for (int blk=0; blk<16; blk+=8) {
                            float s[8]; for(int k=0;k<8;k++) s[k]=g;
                            s[1]=mac(r,s[0],s[1],m_inner); s[3]=mac(r,s[2],s[3],m_inner); s[5]=mac(r,s[4],s[5],m_inner); s[7]=mac(r,s[6],s[7],m_inner);
                            s[2]=mac(r,s[1],s[2],m_inner); s[3]=mac(r2,s[1],s[3],m_inner); s[6]=mac(r,s[5],s[6],m_inner); s[7]=mac(r2,s[5],s[7],m_inner);
                            s[4]=mac(r,s[3],s[4],m_inner); s[5]=mac(r2,s[3],s[5],m_inner); s[6]=mac(r3,s[3],s[6],m_inner); s[7]=mac(r4,s[3],s[7],m_inner);
                            for (int k=0;k<8;k++) {
                                if (m_outer == 0) ya[gi][blk+k] = rp[k]*yp + b*s[k];
                                else if (m_outer == 1) ya[gi][blk+k] = fmaf(rp[k], yp, b*s[k]);
                                else ya[gi][blk+k] = fmaf(b, s[k], rp[k]*yp);
                            }
                            yp = ya[gi][blk+7];
                        }
                    }
                    char tag[64]; snprintf(tag, sizeof(tag), "skl8_fb p=%d mi=%d mo=%d", pmode, m_inner, m_outer);
                    eval_score(tag, ya);
                }
                // 2) Hillis-Steele 8, factored b
                {
                    float ya[4][16];
                    for (int gi=0; gi<4; gi++) {
                        float g = gs[gi], yp = g;
                        for (int blk=0; blk<16; blk+=8) {
                            float s[8], t[8]; for(int k=0;k<8;k++) s[k]=g;
                            for(int k=0;k<8;k++) t[k] = k<1 ? s[k] : mac(r,  s[k-1], s[k], m_inner);
                            for(int k=0;k<8;k++) s[k] = k<2 ? t[k] : mac(r2, t[k-2], t[k], m_inner);
                            for(int k=0;k<8;k++) t[k] = k<4 ? s[k] : mac(r4, s[k-4], s[k], m_inner);
                            for (int k=0;k<8;k++) {
                                if (m_outer == 0) ya[gi][blk+k] = rp[k]*yp + b*t[k];
                                else if (m_outer == 1) ya[gi][blk+k] = fmaf(rp[k], yp, b*t[k]);
                                else ya[gi][blk+k] = fmaf(b, t[k], rp[k]*yp);
                            }
                            yp = ya[gi][blk+7];
                        }
                    }
                    char tag[64]; snprintf(tag, sizeof(tag), "hs8_fb  p=%d mi=%d mo=%d", pmode, m_inner, m_outer);
                    eval_score(tag, ya);
                }
                // 3) Hillis-Steele 8, b inside
                if (m_outer < 2) {
                    float ya[4][16];
                    for (int gi=0; gi<4; gi++) {
                        float g = gs[gi], yp = g;
                        for (int blk=0; blk<16; blk+=8) {
                            float s[8], t[8]; for(int k=0;k<8;k++) s[k]=b*g;
                            for(int k=0;k<8;k++) t[k] = k<1 ? s[k] : mac(r,  s[k-1], s[k], m_inner);
                            for(int k=0;k<8;k++) s[k] = k<2 ? t[k] : mac(r2, t[k-2], t[k], m_inner);
                            for(int k=0;k<8;k++) t[k] = k<4 ? s[k] : mac(r4, s[k-4], s[k], m_inner);
                            for (int k=0;k<8;k++) {
                                ya[gi][blk+k] = (m_outer == 0) ? (rp[k]*yp + t[k]) : fmaf(rp[k], yp, t[k]);
                            }
                            yp = ya[gi][blk+7];
                        }
                    }
                    char tag[64]; snprintf(tag, sizeof(tag), "hs8_in  p=%d mi=%d mo=%d", pmode, m_inner, m_outer);
                    eval_score(tag, ya);
                }
                // 4) Direct Toeplitz, b inside, fma(c[k-j], x[j], acc) or non-fma, both directions
                if (m_outer < 2) {
                    float ya[4][16];
                    for (int gi=0; gi<4; gi++) {
                        float g = gs[gi], yp = g;
                        for (int blk=0; blk<16; blk+=8) {
                            for (int k=0;k<8;k++) {
                                float acc = c[0]*g;
                                for (int j=1;j<=k;j++) acc = mac(c[j], g, acc, m_inner);
                                ya[gi][blk+k] = (m_outer==0) ? (acc + rp[k]*yp) : fmaf(rp[k], yp, acc);
                            }
                            yp = ya[gi][blk+7];
                        }
                    }
                    char tag[64]; snprintf(tag, sizeof(tag), "toep    p=%d mi=%d mo=%d", pmode, m_inner, m_outer);
                    eval_score(tag, ya);
                }
                // 5) Horner factored b
                {
                    float ya[4][16];
                    for (int gi=0; gi<4; gi++) {
                        float g = gs[gi], yp = g;
                        for (int blk=0; blk<16; blk+=8) {
                            float acc = 0.0f;
                            for (int k=0;k<8;k++) {
                                acc = mac(r, acc, g, m_inner);
                                if (m_outer == 0) ya[gi][blk+k] = rp[k]*yp + b*acc;
                                else if (m_outer == 1) ya[gi][blk+k] = fmaf(rp[k], yp, b*acc);
                                else ya[gi][blk+k] = fmaf(b, acc, rp[k]*yp);
                            }
                            yp = ya[gi][blk+7];
                        }
                    }
                    char tag[64]; snprintf(tag, sizeof(tag), "horn_fb p=%d mi=%d mo=%d", pmode, m_inner, m_outer);
                    eval_score(tag, ya);
                }
                // 6) Direct y[k] = yp * rp[k] + (1 - rp[k]) * g  (wait: closed form for constant x, but what about linear ramp?!)
                // For a linear ramp x[k] = x0 + k*dx, does AUVolumeTaper compute CLOSED FORM or general filter?
                // Let's test closed form for constant x: fmaf(1-rp[k], g, rp[k]*yp) vs fmaf(rp[k], yp, (1-rp[k])*g)!
                {
                    float ya[4][16];
                    for (int gi=0; gi<4; gi++) {
                        float g = gs[gi], yp = g;
                        for (int blk=0; blk<16; blk+=8) {
                            for (int k=0;k<8;k++) {
                                float omr = 1.0f - rp[k];
                                if (m_outer == 0) ya[gi][blk+k] = rp[k]*yp + omr*g;
                                else if (m_outer == 1) ya[gi][blk+k] = fmaf(rp[k], yp, omr*g);
                                else ya[gi][blk+k] = fmaf(omr, g, rp[k]*yp);
                            }
                            yp = ya[gi][blk+7];
                        }
                    }
                    char tag[64]; snprintf(tag, sizeof(tag), "closed  p=%d mi=%d mo=%d", pmode, m_inner, m_outer);
                    eval_score(tag, ya);
                }
            }
        }
    }
    printf("Done.\n");
    return 0;
}
