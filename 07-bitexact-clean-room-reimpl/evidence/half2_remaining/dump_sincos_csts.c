#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static void y_interval(float y, double *lo, double *hi) {
    uint32_t uy = f2u(y);
    float prev, next;
    if (y > 0.0f) { prev = u2f(uy - 1); next = u2f(uy + 1); }
    else if (y < 0.0f) { prev = u2f(uy + 1); next = u2f(uy - 1); }
    else { *lo = -ldexp(1.0, -150); *hi = ldexp(1.0, -150); return; }
    *lo = 0.5 * ((double)y + (double)prev);
    *hi = 0.5 * ((double)y + (double)next);
}

int main(void) {
    double s3 = -0x1.5555452e0bcaep-3;
    double s5 =  0x1.11073eff50e9fp-7;
    double s7 = -0x1.99464a47f575fp-13;
    double c2 = -0x1.ffffffc40f556p-2;
    double c4 =  0x1.5555397ee021cp-5;
    double c6 = -0x1.6c06a9cbb0363p-10;
    double c8 =  0x1.98c6b89c17484p-16;

    uint32_t u_pio4 = f2u((float)(M_PI / 4.0));
    FILE *fs = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half2_remaining/sin_csts.bin", "wb");
    FILE *fc = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half2_remaining/cos_csts.bin", "wb");

    /* Scan ALL of [0x39000000, u_pio4], saving ALL diffs + very tight non-diffs across every exponent! */
    int ns = 0, nc = 0;
    for (uint32_t u = 0x39000000u; u <= u_pio4; u++) {
        float x = u2f(u);
        double r = (double)x, r2 = r * r;

        float ys = sinf(x);
        double ps = fma(r * r2, fma(r2, fma(r2, s7, s5), s3), r);
        double lo, hi;
        y_interval(ys, &lo, &hi);
        double tol_s = 1e-11 * (r * r2) + 1e-15;
        if (f2u((float)ps) != f2u(ys) || ps - lo < tol_s || hi - ps < tol_s) {
            double rec[3] = {r, lo, hi};
            fwrite(rec, sizeof(double), 3, fs);
            ns++;
        }

        float yc = cosf(x);
        double pc = fma(r2, fma(r2, fma(r2, fma(r2, c8, c6), c4), c2), 1.0);
        y_interval(yc, &lo, &hi);
        double tol_c = 1e-10 * r2 + 1e-15;
        if (f2u((float)pc) != f2u(yc) || pc - lo < tol_c || hi - pc < tol_c) {
            double rec[3] = {r, lo, hi};
            fwrite(rec, sizeof(double), 3, fc);
            nc++;
        }
    }
    fclose(fs); fclose(fc);
    printf("Saved tight constraints: sin=%d, cos=%d\n", ns, nc);
    return 0;
}
