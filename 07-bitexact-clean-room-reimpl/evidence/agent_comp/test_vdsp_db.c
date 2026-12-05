
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static float bspline_eval_f32(const float knots[11], float x_db, float thr, float step, int mode) {
    float u = (x_db - thr) / step + 5.0f;
    if (u <= 0.0f) return knots[0];
    if (u >= 10.0f) return knots[10];
    int idx = (int)u;
    if (idx > 9) idx = 9;
    float t = u - (float)idx;
    float c0 = knots[idx - 1 < 0 ? 0 : idx - 1];
    float c1 = knots[idx];
    float c2 = knots[idx + 1];
    float c3 = knots[idx + 2 > 10 ? 10 : idx + 2];
    if (mode == 0) {
        // cubic B-spline standard basis
        float om = 1.0f - t;
        float b0 = (om * om * om) / 6.0f;
        float b1 = (3.0f * t * t * t - 6.0f * t * t + 4.0f) / 6.0f;
        float b2 = (-3.0f * t * t * t + 3.0f * t * t + 3.0f * t + 1.0f) / 6.0f;
        float b3 = (t * t * t) / 6.0f;
        return b0 * c0 + b1 * c1 + b2 * c2 + b3 * c3;
    } else if (mode == 1) {
        // Horner form in t with 1/6 at end
        float a3 = -c0 + 3.0f * c1 - 3.0f * c2 + c3;
        float a2 = 3.0f * c0 - 6.0f * c1 + 3.0f * c2;
        float a1 = -3.0f * c0 + 3.0f * c2;
        float a0 = c0 + 4.0f * c1 + c2;
        return (((a3 * t + a2) * t + a1) * t + a0) * (1.0f / 6.0f);
    } else if (mode == 2) {
        // double precision basis + cast
        double td = (double)u - (double)idx;
        double om = 1.0 - td;
        double b0 = (om * om * om) / 6.0;
        double b1 = (3.0 * td * td * td - 6.0 * td * td + 4.0) / 6.0;
        double b2 = (-3.0 * td * td * td + 3.0 * td * td + 3.0 * td + 1.0) / 6.0;
        double b3 = (td * td * td) / 6.0;
        return (float)(b0 * c0 + b1 * c1 + b2 * c2 + b3 * c3);
    } else {
        // Catmull-Rom / cubic Hermite? No, check pure double u from x_db
        double ud = ((double)x_db - (double)thr) / (double)step + 5.0;
        int id = (int)ud; if (id > 9) id = 9;
        double td = ud - id;
        double om = 1.0 - td;
        double b0 = (om * om * om) / 6.0;
        double b1 = (3.0 * td * td * td - 6.0 * td * td + 4.0) / 6.0;
        double b2 = (-3.0 * td * td * td + 3.0 * td * td + 3.0 * td + 1.0) / 6.0;
        double b3 = (td * td * td) / 6.0;
        return (float)(b0 * c0 + b1 * c1 + b2 * c2 + b3 * c3);
    }
}

void run_test(void) {
    // AID37 B0 params
    float thr = -34.837528228759766f;
    float rat = 4.5f;
    float gr  = -20.546785354614258f;
    float mk  = 2.200002670288086f;
    float step = 12.0f; // Wait: check actual knot spacing in stage07_comp.c!
    printf("Testing vDSP_vdbcon...\n");
    double test_dbs[8] = {-37.5, -32.5, -27.5, -26.15, -26.10, -25.85, -22.5, -15.0};
    uint32_t oracle_hex[8] = {0x3f8ef2a2, 0x3f6b70b9, 0x3f32c313, 0x3f240b50,
                              0x3f238240, 0x3f20d7a7, 0x3efe38d4, 0x3e8b9827};
    float one = 1.0f;
    for (int i = 0; i < 8; i++) {
        float amp = (float)pow(10.0, test_dbs[i] / 20.0);
        // Wait: in Wire B0, bw_gain = 1.0f (or check exact bw_gain)!
        float db_vdsp = 0.0f;
        vDSP_vdbcon(&amp, 1, &one, &db_vdsp, 1, 1, 1);
        float db_log10f = 20.0f * log10f(amp);
        printf("db=%.2f amp=%.9g: vdsp=%.9f log10f=%.9f diff=%.3e\n",
               test_dbs[i], amp, db_vdsp, db_log10f, db_vdsp - db_log10f);
    }
}
