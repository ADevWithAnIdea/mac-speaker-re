#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static inline float eval_p0(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]), c[0]);
    return fmaf(r2, p, r);
}
static inline float eval_p1(float r, const float c[6]) { // Estrin-3
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r2, fmaf(r, c[5], c[4]), fmaf(r, c[3], c[2])), c[1]), c[0]);
    return fmaf(r2, p, r);
}
static inline float eval_p2(float r, const float c[6]) { // Estrin on c5,c6,c7
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r, fmaf(r2, c[5], fmaf(r, c[4], c[3])), c[2]), c[1]), c[0]);
    return fmaf(r2, p, r);
}
// Wait: what about fmaf(r2, c0, r) vs fmaf(r2, p, r) where p = fmaf(r, ..., c0)?
// What about c[5] = c7, c[4] = c6... what about Estrin on c3,c4,c5,c6,c7:
// p = c0 + r * ((c1 + r*c2) + r2*((c3 + r*c4) + r2*c5))?
static inline float eval_p3(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r2, fmaf(r2, c[5], fmaf(r, c[4], c[3])), fmaf(r, c[2], c[1])), c[0]);
    return fmaf(r2, p, r);
}

int main(void) {
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));

    // Combine misses of BOTH previous candidates so our hard set brackets from BOTH sides!
    float cA[6] = { 0.5f, u2f(0x3e2aaaaa), u2f(0x3d2aa9c1), u2f(0x3c088907), u2f(0x3ab743c5), u2f(0x39507198) };
    float cB[6] = { 0.5f, u2f(0x3e2aaaaa), u2f(0x3d2aa9c1), u2f(0x3c088909), u2f(0x3ab743cc), u2f(0x395060f7) };

    size_t cap = 60000;
    uint32_t *pu = malloc(cap * sizeof(uint32_t));
    uint32_t *py = malloc(cap * sizeof(uint32_t));
    size_t np = 0;

    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? f2u(0.03f) : f2u(-0.03f);
        uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
        for (uint32_t u = a; u <= b; u += CHUNK) {
            int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) {
                uint32_t r = f2u(ym[i]);
                if (f2u(eval_p0(in[i], cA)) != r || f2u(eval_p0(in[i], cB)) != r || ((u + i) % 9973 == 0)) {
                    if (np < cap) { pu[np] = u + i; py[np] = r; np++; }
                }
            }
        }
    }
    printf("Combined bracketed hard set: %zu pts\n", np);

    // CEGIS loop on eval_p0 (also check p1, p2, p3 on the bracketed set!)
    for (int mode = 0; mode < 4; mode++) {
        float bc[6]; for (int k = 0; k < 6; k++) bc[k] = cB[k];
        uint64_t best_m = np + 1;

        for (uint32_t u5 = 0x3c088904u; u5 <= 0x3c088918u; u5++) {
            uint32_t best_u7 = 0x39506000u; uint64_t bm7 = np + 1;
            for (uint32_t u7 = 0x39502000u; u7 <= 0x39509000u; u7 += 128) {
                float tc[6] = {0.5f, bc[1], bc[2], u2f(u5), bc[4], u2f(u7)};
                uint64_t m = 0;
                for (size_t i = 0; i < np; i++) {
                    float x = u2f(pu[i]);
                    float y = (mode==0)?eval_p0(x,tc):(mode==1)?eval_p1(x,tc):(mode==2)?eval_p2(x,tc):eval_p3(x,tc);
                    if (f2u(y) != py[i]) { m++; if (m >= bm7) break; }
                }
                if (m < bm7) { bm7 = m; best_u7 = u7; }
            }
            for (int32_t d = -128; d <= 128; d++) {
                float tc[6] = {0.5f, bc[1], bc[2], u2f(u5), bc[4], u2f(best_u7 + d)};
                uint64_t m = 0;
                for (size_t i = 0; i < np; i++) {
                    float x = u2f(pu[i]);
                    float y = (mode==0)?eval_p0(x,tc):(mode==1)?eval_p1(x,tc):(mode==2)?eval_p2(x,tc):eval_p3(x,tc);
                    if (f2u(y) != py[i]) { m++; if (m >= best_m) break; }
                }
                if (m < best_m) { best_m = m; for (int k = 0; k < 6; k++) bc[k] = tc[k]; }
            }
        }
        // Optimize even (u4, u6)
        for (uint32_t u4 = 0x3d2aa9bfu; u4 <= 0x3d2aa9c3u; u4++) {
            for (uint32_t u6 = 0x3ab74340u; u6 <= 0x3ab74500u; u6 += 2) {
                float tc[6] = {0.5f, bc[1], u2f(u4), bc[3], u2f(u6), bc[5]};
                uint64_t m = 0;
                for (size_t i = 0; i < np; i++) {
                    float x = u2f(pu[i]);
                    float y = (mode==0)?eval_p0(x,tc):(mode==1)?eval_p1(x,tc):(mode==2)?eval_p2(x,tc):eval_p3(x,tc);
                    if (f2u(y) != py[i]) { m++; if (m >= best_m) break; }
                }
                if (m < best_m) { best_m = m; for (int k = 0; k < 6; k++) bc[k] = tc[k]; }
            }
        }
        // Fine 1-ULP pass on u6 and u7
        for (int32_t d6 = -4; d6 <= 4; d6++)
        for (int32_t d7 = -16; d7 <= 16; d7++) {
            float tc[6] = {0.5f, bc[1], bc[2], bc[3], u2f(f2u(bc[4])+d6), u2f(f2u(bc[5])+d7)};
            uint64_t m = 0;
            for (size_t i = 0; i < np; i++) {
                float x = u2f(pu[i]);
                float y = (mode==0)?eval_p0(x,tc):(mode==1)?eval_p1(x,tc):(mode==2)?eval_p2(x,tc):eval_p3(x,tc);
                if (f2u(y) != py[i]) { m++; if (m >= best_m) break; }
            }
            if (m < best_m) { best_m = m; for (int k = 0; k < 6; k++) bc[k] = tc[k]; }
        }
        printf("  mode %d: best_m = %llu / %zu | [0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
               mode, best_m, np, f2u(bc[0]), f2u(bc[1]), f2u(bc[2]), f2u(bc[3]), f2u(bc[4]), f2u(bc[5]));

        if (best_m < 50) {
            uint64_t ex0 = 0, exk = 0;
            for (int sgn = 0; sgn < 2; sgn++) {
                uint32_t a = (sgn == 0) ? 0x32800000u : 0xb2800000u;
                uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
                for (uint32_t u = a; u <= b; u += CHUNK) {
                    int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
                    for (int i = 0; i < k; i++) in[i] = u2f(u + i);
                    vvexpm1f(ym, in, &k);
                    for (int i = 0; i < k; i++) {
                        float x = in[i];
                        float y = (mode==0)?eval_p0(x,bc):(mode==1)?eval_p1(x,bc):(mode==2)?eval_p2(x,bc):eval_p3(x,bc);
                        if (f2u(y) != f2u(ym[i])) ex0++;
                    }
                }
            }
            float inv_ln2 = u2f(0x3fb8aa3bu), hi = u2f(0x3f317000u), lo = u2f(0x3805fdf4u);
            for (uint32_t u = 0x3eb17219u; u <= f2u(18.0f); u += CHUNK) {
                int k = (f2u(18.0f) - u + 1 < (uint32_t)CHUNK) ? (int)(f2u(18.0f) - u + 1) : CHUNK;
                for (int i = 0; i < k; i++) in[i] = u2f(u + i);
                vvexpm1f(ym, in, &k);
                for (int i = 0; i < k; i++) {
                    float x = in[i];
                    float kf = rintf(x * inv_ln2);
                    int ki = (int)kf;
                    float r = fmaf(-kf, lo, fmaf(-kf, hi, x));
                    float p = (mode==0)?eval_p0(r,bc):(mode==1)?eval_p1(r,bc):(mode==2)?eval_p2(r,bc):eval_p3(r,bc);
                    float scale = u2f((uint32_t)((ki + 127) << 23));
                    float y = fmaf(scale, 1.0f + p, -1.0f);
                    if (f2u(y) != f2u(ym[i])) exk++;
                }
            }
            printf("    EXHAUSTIVE k=0: %llu misses | k!=0 [0.34657, 18.0]: %llu misses\n", ex0, exk);
        }
    }

    free(in); free(ym); free(pu); free(py);
    return 0;
}
