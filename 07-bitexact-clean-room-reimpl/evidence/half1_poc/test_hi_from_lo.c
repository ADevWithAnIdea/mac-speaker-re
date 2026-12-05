#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    float r = expf(-1.0f / 80.0f);
    float b = 1.0f - r;
    float r2 = r*r, r3 = r2*r, r4a = r2*r2, r4b = r3*r;

    // 1) Test on mvsc = 1.0, 0.5, 0.37, 0.25 (const g)!
    float gs[4] = {1.0f, 0.1734115183f, 0.09683485329f, 0.05137867481f};
    const char *gn[4] = {"1.0 ", "0.5 ", "0.37", "0.25"};
    int tgt[4][16] = {
        {0,0,0,0,0,0,-1,0, 0,0,0,0,0,0,-1,0},
        {0,0,0,0,0,0,-1,-1, -1,-1,-1,-1,-1,-1,-2,-2},
        {0,0,0,0,0,0,0,-1, -1,-1,-1,-1,-1,-1,-1,-2},
        {0,0,0,1,0,0,0,0, 0,0,0,1,0,0,0,0}
    };

    for (int r4m = 0; r4m < 2; r4m++) {
        float r4 = r4m == 0 ? r4a : r4b;
        for (int fm = 0; fm < 2; fm++) {
            int score = 0;
            for (int gi = 0; gi < 4; gi++) {
                float g = gs[gi], yp = g;
                uint32_t ug = bits(g);
                float v0=g, v1=fmaf(r,v0,g), v2=fmaf(r,v1,g), v3=fmaf(r,v2,g);
                float s0=b*v0, s1=b*v1, s2=b*v2, s3=b*v3;
                // s_hi for constant g is s3 for all 4 lanes!
                float y[16];
                for (int blk = 0; blk < 16; blk += 8) {
                    float t0 = r * yp;
                    y[blk+0] = t0 + s0;
                    y[blk+1] = fmaf(r,  t0, s1);
                    y[blk+2] = fmaf(r2, t0, s2);
                    y[blk+3] = fmaf(r3, t0, s3);
                    for (int k = 0; k < 4; k++) {
                        y[blk+4+k] = fm ? fmaf(r4, y[blk+k], s3) : (r4 * y[blk+k] + s3);
                    }
                    yp = y[blk+7];
                }
                for (int k = 0; k < 16; k++)
                    if ((int)bits(y[k]) - (int)ug == tgt[gi][k]) score++;
            }
            printf("r4m=%d fm=%d: score=%d/64\n", r4m, fm, score);
        }
    }

    // 2) Test on pg6_bs8_512.f32!
    FILE *fp = fopen("pg6_bs8_512.f32", "rb");
    float raw[1024]; fread(raw, sizeof(float), 1024, fp); fclose(fp);
    float ref8[512]; for (int i=0;i<512;i++) ref8[i] = raw[i*2];
    float g0 = 1.0f, g1 = from_bits(0x3f004dcf);
    float ramp8[512];
    vDSP_vgen(&g0, &g1, ramp8, 1, 8);
    for (int i=8;i<512;i++) ramp8[i] = g1;

    for (int r4m = 0; r4m < 2; r4m++) {
        float r4 = r4m == 0 ? r4a : r4b;
        for (int fm = 0; fm < 2; fm++) {
            float yp = 1.0f, out[512];
            for (int blk = 0; blk < 512; blk += 8) {
                float *x = ramp8 + blk;
                float t0 = r * yp;
                float v0=x[0], v1=fmaf(r,v0,x[1]), v2=fmaf(r,v1,x[2]), v3=fmaf(r,v2,x[3]);
                out[blk+0] = t0 + b*v0;
                out[blk+1] = fmaf(r,  t0, b*v1);
                out[blk+2] = fmaf(r2, t0, b*v2);
                out[blk+3] = fmaf(r3, t0, b*v3);
                // hi lanes: s_hi[k] = b * (x[4+k] + r*x[3+k] + r2*x[2+k] + r3*x[1+k])
                for (int k = 0; k < 4; k++) {
                    float h = fmaf(r, fmaf(r, fmaf(r, x[1+k], x[2+k]), x[3+k]), x[4+k]);
                    out[blk+4+k] = fm ? fmaf(r4, out[blk+k], b*h) : (r4 * out[blk+k] + b*h);
                }
                yp = out[blk+7];
            }
            int d = 0, first = -1;
            for (int i=0;i<512;i++) if (bits(out[i]) != bits(ref8[i])) { d++; if (first<0) first=i; }
            printf("pg6_bs8 r4m=%d fm=%d: diffs=%d/512 (first=%d)\n", r4m, fm, d, first);
        }
    }
    return 0;
}
