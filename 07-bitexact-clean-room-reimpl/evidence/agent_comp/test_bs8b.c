
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static int32_t ulp_diff(float a, uint32_t target) { return (int32_t)(f2u(a) - target); }

static void build_knots(double kd[11], float kf[11], int kmode) {
    float thr = -34.837528228759766f;
    float rat = 4.5f;
    float gr  = -20.546785354614258f;
    float mk  = 2.200002670288086f;
    double slope_d = 1.0 - 1.0 / (double)rat;
    float  slope_f = 1.0f - 1.0f / rat;
    double mk_d = pow(10.0, (double)mk / 20.0);
    float  mk_f = __exp10f(mk * 0.05f);
    for (int j = 0; j < 11; j++) {
        double xdb_d = -100.0 + 12.0 * j;
        float  xdb_f = -100.0f + 12.0f * j;
        double gdb_d = (xdb_d > (double)thr) ? fmax(-slope_d * (xdb_d - (double)thr), (double)gr) : 0.0;
        float  gdb_f = (xdb_f > thr) ? fmaxf(-slope_f * (xdb_f - thr), gr) : 0.0f;
        if (kmode == 0) { kd[j] = pow(10.0, (gdb_d + (double)mk) / 20.0); kf[j] = (float)kd[j]; }
        else if (kmode == 1) { kd[j] = pow(10.0, gdb_d / 20.0) * mk_d; kf[j] = (float)kd[j]; }
        else if (kmode == 2) { kf[j] = __exp10f((gdb_f + mk) / 20.0f); kd[j] = kf[j]; }
        else if (kmode == 3) { kf[j] = __exp10f((gdb_f + mk) * 0.05f); kd[j] = kf[j]; }
        else if (kmode == 4) { kf[j] = __exp10f(gdb_f * 0.05f) * mk_f; kd[j] = kf[j]; }
        else if (kmode == 5) { kf[j] = expf((gdb_f + mk) * 0.11512925464970229f); kd[j] = kf[j]; }
        else if (kmode == 6) { kf[j] = (float)exp((gdb_d + (double)mk) * (log(10.0)/20.0)); kd[j] = exp((gdb_d + (double)mk) * (log(10.0)/20.0)); }
        else if (kmode == 7) {
            // float32 xdb, gdb, then expf(gdb * ln10/20) * expf(mk * ln10/20)
            float c = 0.11512925464970229f;
            kf[j] = expf(gdb_f * c) * expf(mk * c); kd[j] = kf[j];
        }
    }
}

void sweep(void) {
    double test_dbs[8] = {-37.5, -32.5, -27.5, -26.15, -26.10, -25.85, -22.5, -15.0};
    uint32_t oracle_hex[8] = {0x3f8ef2a2, 0x3f6b70b9, 0x3f32c313, 0x3f240b50,
                              0x3f238240, 0x3f20d7a7, 0x3efe38d4, 0x3e8b9827};
    double kd[11]; float kf[11];
    float one = 1.0f;
    for (int km = 0; km < 8; km++) {
        build_knots(kd, kf, km);
        for (int hm = 0; hm < 8; hm++) {
            int sum = 0, d[8];
            for (int i = 0; i < 8; i++) {
                float amp = (float)pow(10.0, test_dbs[i] / 20.0);
                float db;
                vDSP_vdbcon(&amp, 1, &one, &db, 1, 1, 1);
                float t = (db + 100.0f) * (1.0f / 12.0f);
                int k = (int)floorf(t); if (k < 0) k = 0; if (k >= 10) k = 9;
                float u = t - (float)k;
                int i0 = k > 0 ? k - 1 : 0, i1 = k, i2 = k + 1, i3 = k + 2 <= 10 ? k + 2 : 10;
                float c0 = kf[i0], c1 = kf[i1], c2 = kf[i2], c3 = kf[i3];
                float a3, a2, a1, a0, g;
                if (hm == 0) {
                    // double-precomputed Horner coeffs cast to float, non-FMA eval
                    a3 = (float)((-kd[i0] + 3.0*kd[i1] - 3.0*kd[i2] + kd[i3]) / 6.0);
                    a2 = (float)(( 3.0*kd[i0] - 6.0*kd[i1] + 3.0*kd[i2]) / 6.0);
                    a1 = (float)((-3.0*kd[i0] + 3.0*kd[i2]) / 6.0);
                    a0 = (float)(( kd[i0] + 4.0*kd[i1] + kd[i2]) / 6.0);
                    g = ((a3 * u + a2) * u + a1) * u + a0;
                } else if (hm == 1) {
                    // double-precomputed Horner coeffs cast to float, FMA eval
                    a3 = (float)((-kd[i0] + 3.0*kd[i1] - 3.0*kd[i2] + kd[i3]) / 6.0);
                    a2 = (float)(( 3.0*kd[i0] - 6.0*kd[i1] + 3.0*kd[i2]) / 6.0);
                    a1 = (float)((-3.0*kd[i0] + 3.0*kd[i2]) / 6.0);
                    a0 = (float)(( kd[i0] + 4.0*kd[i1] + kd[i2]) / 6.0);
                    g = fmaf(fmaf(fmaf(a3, u, a2), u, a1), u, a0);
                } else if (hm == 2) {
                    // simplified float coeffs: 0.5*(c0 - 2*c1 + c2), 0.5*(c2 - c0)
                    a3 = (-c0 + 3.0f*c1 - 3.0f*c2 + c3) * (1.0f / 6.0f);
                    a2 = 0.5f * (c0 - 2.0f*c1 + c2);
                    a1 = 0.5f * (c2 - c0);
                    a0 = (c0 + 4.0f*c1 + c2) * (1.0f / 6.0f);
                    g = ((a3 * u + a2) * u + a1) * u + a0;
                } else if (hm == 3) {
                    a3 = (-c0 + 3.0f*c1 - 3.0f*c2 + c3) * (1.0f / 6.0f);
                    a2 = 0.5f * (c0 - 2.0f*c1 + c2);
                    a1 = 0.5f * (c2 - c0);
                    a0 = (c0 + 4.0f*c1 + c2) * (1.0f / 6.0f);
                    g = fmaf(fmaf(fmaf(a3, u, a2), u, a1), u, a0);
                } else if (hm == 4) {
                    // vDSP_vpoly
                    a3 = (float)((-kd[i0] + 3.0*kd[i1] - 3.0*kd[i2] + kd[i3]) / 6.0);
                    a2 = (float)(( 3.0*kd[i0] - 6.0*kd[i1] + 3.0*kd[i2]) / 6.0);
                    a1 = (float)((-3.0*kd[i0] + 3.0*kd[i2]) / 6.0);
                    a0 = (float)(( kd[i0] + 4.0*kd[i1] + kd[i2]) / 6.0);
                    float poly[4] = {a3, a2, a1, a0};
                    vDSP_vpoly(poly, 1, &u, 1, &g, 1, 1, 3);
                } else if (hm == 5) {
                    // direct power u2=u*u, u3=u2*u
                    a3 = (-c0 + 3.0f*c1 - 3.0f*c2 + c3) / 6.0f;
                    a2 = (3.0f*c0 - 6.0f*c1 + 3.0f*c2) / 6.0f;
                    a1 = (-3.0f*c0 + 3.0f*c2) / 6.0f;
                    a0 = (c0 + 4.0f*c1 + c2) / 6.0f;
                    float u2 = u * u, u3 = u2 * u;
                    g = a0 + a1 * u + a2 * u2 + a3 * u3;
                } else if (hm == 6) {
                    // Horner on unscaled coeffs, then * (1/6)
                    a3 = -c0 + 3.0f*c1 - 3.0f*c2 + c3;
                    a2 = 3.0f*c0 - 6.0f*c1 + 3.0f*c2;
                    a1 = -3.0f*c0 + 3.0f*c2;
                    a0 = c0 + 4.0f*c1 + c2;
                    g = (fmaf(fmaf(fmaf(a3, u, a2), u, a1), u, a0)) * (1.0f / 6.0f);
                } else {
                    // Horner on unscaled coeffs, then / 6.0f
                    a3 = -c0 + 3.0f*c1 - 3.0f*c2 + c3;
                    a2 = 3.0f*c0 - 6.0f*c1 + 3.0f*c2;
                    a1 = -3.0f*c0 + 3.0f*c2;
                    a0 = c0 + 4.0f*c1 + c2;
                    g = (((a3 * u + a2) * u + a1) * u + a0) / 6.0f;
                }
                d[i] = ulp_diff(g, oracle_hex[i]);
                sum += (d[i] < 0 ? -d[i] : d[i]);
            }
            if (sum <= 2) {
                printf("km=%d hm=%d | sum=%d | diffs=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
                       km, hm, sum, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]);
            }
        }
    }
}
