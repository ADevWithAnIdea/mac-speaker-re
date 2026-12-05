
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static int32_t ulp_diff(float a, uint32_t target) { return (int32_t)(f2u(a) - target); }

static void build_knots(float knots[11], int kmode) {
    float thr = -34.837528228759766f;
    float rat = 4.5f;
    float gr  = -20.546785354614258f;
    float mk  = 2.200002670288086f;
    double slope_d = 1.0 - 1.0 / (double)rat;
    float  slope_f = 1.0f - 1.0f / rat;
    double mk_d = pow(10.0, (double)mk / 20.0);
    float  mk_f = powf(10.0f, mk / 20.0f);
    for (int j = 0; j < 11; j++) {
        double xdb_d = -100.0 + 12.0 * j;
        float  xdb_f = -100.0f + 12.0f * j;
        double gdb_d = (xdb_d > (double)thr) ? fmax(-slope_d * (xdb_d - (double)thr), (double)gr) : 0.0;
        float  gdb_f = (xdb_f > thr) ? fmaxf(-slope_f * (xdb_f - thr), gr) : 0.0f;
        if (kmode == 0) knots[j] = (float)(pow(10.0, gdb_d / 20.0) * mk_d);
        else if (kmode == 1) knots[j] = powf(10.0f, (gdb_f + mk) / 20.0f);
        else if (kmode == 2) knots[j] = powf(10.0f, gdb_f / 20.0f) * mk_f;
        else if (kmode == 3) knots[j] = (float)pow(10.0, (gdb_d + (double)mk) / 20.0);
        else if (kmode == 4) knots[j] = expf((gdb_f + mk) * (float)(log(10.0) / 20.0));
        else if (kmode == 5) knots[j] = powf(10.0f, (gdb_f + mk) * 0.05f);
    }
}

static float eval_bs(const float knots[11], float amp, int db_mode, int t_mode, int sp_mode) {
    float db;
    if (db_mode == 0) {
        db = 20.0f * log10f(amp);
    } else if (db_mode == 1) {
        float one = 1.0f;
        vDSP_vdbcon(&amp, 1, &one, &db, 1, 1, 1);
    } else if (db_mode == 2) {
        db = (float)(20.0 * log10((double)amp));
    } else {
        db = 20.0f * (logf(amp) / logf(10.0f));
    }

    float t;
    if (t_mode == 0) t = (db + 100.0f) / 12.0f;
    else if (t_mode == 1) t = (db + 100.0f) * (1.0f / 12.0f);
    else t = fmaf(db, 1.0f / 12.0f, 100.0f / 12.0f);

    int k = (int)floorf(t);
    if (k < 0) k = 0;
    if (k >= 10) k = 9;
    float u = t - (float)k;
    int i0 = k > 0 ? k - 1 : 0;
    int i1 = k;
    int i2 = k + 1;
    int i3 = k + 2 <= 10 ? k + 2 : 10;
    float c0 = knots[i0], c1 = knots[i1], c2 = knots[i2], c3 = knots[i3];

    if (sp_mode == 0) {
        // standard float32 basis, * (1/6)
        float om = 1.0f - u;
        float B0 = (om * om * om) * (1.0f / 6.0f);
        float B1 = (3.0f * u * u * u - 6.0f * u * u + 4.0f) * (1.0f / 6.0f);
        float B2 = (-3.0f * u * u * u + 3.0f * u * u + 3.0f * u + 1.0f) * (1.0f / 6.0f);
        float B3 = (u * u * u) * (1.0f / 6.0f);
        return B0 * c0 + B1 * c1 + B2 * c2 + B3 * c3;
    } else if (sp_mode == 1) {
        // / 6.0f at end
        float om = 1.0f - u;
        float B0 = (om * om * om);
        float B1 = (3.0f * u * u * u - 6.0f * u * u + 4.0f);
        float B2 = (-3.0f * u * u * u + 3.0f * u * u + 3.0f * u + 1.0f);
        float B3 = (u * u * u);
        return (B0 * c0 + B1 * c1 + B2 * c2 + B3 * c3) / 6.0f;
    } else if (sp_mode == 2) {
        // Horner form
        float a3 = (-c0 + 3.0f * c1 - 3.0f * c2 + c3) / 6.0f;
        float a2 = (3.0f * c0 - 6.0f * c1 + 3.0f * c2) / 6.0f;
        float a1 = (-3.0f * c0 + 3.0f * c2) / 6.0f;
        float a0 = (c0 + 4.0f * c1 + c2) / 6.0f;
        return ((a3 * u + a2) * u + a1) * u + a0;
    } else if (sp_mode == 3) {
        // Horner with fmaf
        float a3 = (-c0 + 3.0f * c1 - 3.0f * c2 + c3) * (1.0f / 6.0f);
        float a2 = (3.0f * c0 - 6.0f * c1 + 3.0f * c2) * (1.0f / 6.0f);
        float a1 = (-3.0f * c0 + 3.0f * c2) * (1.0f / 6.0f);
        float a0 = (c0 + 4.0f * c1 + c2) * (1.0f / 6.0f);
        return fmaf(fmaf(fmaf(a3, u, a2), u, a1), u, a0);
    } else if (sp_mode == 4) {
        // double precision basis (from float u)
        double ud = (double)u, om = 1.0 - ud;
        double B0 = (om * om * om) / 6.0;
        double B1 = (3.0 * ud * ud * ud - 6.0 * ud * ud + 4.0) / 6.0;
        double B2 = (-3.0 * ud * ud * ud + 3.0 * ud * ud + 3.0 * ud + 1.0) / 6.0;
        double B3 = (ud * ud * ud) / 6.0;
        return (float)(B0 * c0 + B1 * c1 + B2 * c2 + B3 * c3);
    } else {
        // De Boor's algorithm
        // Wait: uniform cubic B-spline with knots at ..., k-2, k-1, k, k+1, k+2, k+3
        float d0 = c0, d1 = c1, d2 = c2, d3 = c3;
        float e1 = ((2.0f - u) * d0 + (1.0f + u) * d1) / 3.0f;
        float e2 = ((1.0f - u) * d1 + (2.0f + u) * d2) / 3.0f;
        float e3 = ((-u) * d2 + (3.0f + u) * d3) / 3.0f; // Wait: standard uniform Cox-de Boor:
        // Actually check standard form:
        // Level 1 (denom 3): a_i = (u - (i-3))/3 = (u+2)/3, (u+1)/3, u/3
        float p1 = ((1.0f - u) * d0 + (2.0f + u) * d1) / 3.0f;
        float p2 = ((2.0f - u) * d1 + (1.0f + u) * d2) / 3.0f;
        float p3 = ((3.0f - u) * d2 + u * d3) / 3.0f;
        // Level 2 (denom 2):
        float q1 = ((1.0f - u) * p1 + (1.0f + u) * p2) * 0.5f;
        float q2 = ((2.0f - u) * p2 + u * p3) * 0.5f;
        // Level 3 (denom 1):
        return (1.0f - u) * q1 + u * q2;
    }
}

void sweep(void) {
    double test_dbs[8] = {-37.5, -32.5, -27.5, -26.15, -26.10, -25.85, -22.5, -15.0};
    uint32_t oracle_hex[8] = {0x3f8ef2a2, 0x3f6b70b9, 0x3f32c313, 0x3f240b50,
                              0x3f238240, 0x3f20d7a7, 0x3efe38d4, 0x3e8b9827};
    float knots[11];
    int best_sum = 9999;
    for (int km = 0; km < 6; km++) {
        build_knots(knots, km);
        for (int dm = 0; dm < 4; dm++) {
            for (int tm = 0; tm < 3; tm++) {
                for (int sm = 0; sm < 6; sm++) {
                    int sum = 0, mx = 0;
                    int d[8];
                    for (int i = 0; i < 8; i++) {
                        float amp = (float)pow(10.0, test_dbs[i] / 20.0);
                        float g = eval_bs(knots, amp, dm, tm, sm);
                        d[i] = ulp_diff(g, oracle_hex[i]);
                        int ad = d[i] < 0 ? -d[i] : d[i];
                        sum += ad;
                        if (ad > mx) mx = ad;
                    }
                    if (sum <= 10 || sum < best_sum) {
                        if (sum < best_sum) best_sum = sum;
                        printf("km=%d dm=%d tm=%d sm=%d | sum=%2d max=%d | diffs=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
                               km, dm, tm, sm, sum, mx, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]);
                    }
                }
            }
        }
    }
}
