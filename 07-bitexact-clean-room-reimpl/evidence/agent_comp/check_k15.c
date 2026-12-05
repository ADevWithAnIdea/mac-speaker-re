
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

void check_knots(void) {
    float thr = -34.837528228759766f, rat = 4.5f, gr = -20.546785354614258f, mk = 2.200002670288086f;
    double slope_d = 1.0 - 1.0 / (double)rat;
    float  slope_f = 1.0f - 1.0f / rat;
    printf("mk_f64     = 0x%08x\n", f2u((float)pow(10.0, (double)mk / 20.0)));
    printf("mk_powf/20 = 0x%08x\n", f2u(powf(10.0f, mk / 20.0f)));
    printf("mk_powf*05 = 0x%08x\n", f2u(powf(10.0f, mk * 0.05f)));
    printf("mk_exp10f  = 0x%08x\n", f2u(__exp10f(mk * 0.05f)));
    printf("mk_expf    = 0x%08x\n", f2u(expf(mk * (float)(log(10.0)/20.0))));
    printf("mk_exp2f   = 0x%08x\n", f2u(exp2f(mk * (float)(log2(10.0)/20.0))));

    printf("fg_f64     = 0x%08x\n", f2u((float)pow(10.0, ((double)gr + (double)mk) / 20.0)));
    printf("fg_f64_mul = 0x%08x\n", f2u((float)(pow(10.0, (double)gr / 20.0) * pow(10.0, (double)mk / 20.0))));
    printf("fg_powf/20 = 0x%08x\n", f2u(powf(10.0f, (gr + mk) / 20.0f)));
    printf("fg_powf*05 = 0x%08x\n", f2u(powf(10.0f, (gr + mk) * 0.05f)));
    printf("fg_powf_ml = 0x%08x\n", f2u(powf(10.0f, gr * 0.05f) * powf(10.0f, mk * 0.05f)));
    printf("fg_exp10f  = 0x%08x\n", f2u(__exp10f((gr + mk) * 0.05f)));
    printf("fg_expf    = 0x%08x\n", f2u(expf((gr + mk) * (float)(log(10.0)/20.0))));
    printf("fg_expf_ml = 0x%08x\n", f2u(expf(gr * (float)(log(10.0)/20.0)) * expf(mk * (float)(log(10.0)/20.0))));

    // Check what (c + 4*c + c)/6.0f gives for 0x3fa4e55f and 0x3fa4e560 and 0x3df7bca8 and 0x3df7bca9!
    uint32_t tests[] = {0x3fa4e55f, 0x3fa4e560, 0x3df7bca8, 0x3df7bca9};
    for (int i = 0; i < 4; i++) {
        float c; memcpy(&c, &tests[i], 4);
        float r1 = (c + 4.0f*c + c) / 6.0f;
        float r2 = (c + 4.0f*c + c) * (1.0f / 6.0f);
        printf("c=0x%08x: /6=0x%08x, *(1/6)=0x%08x\n", tests[i], f2u(r1), f2u(r2));
    }

    // ALSO check: what if the spline is evaluated in LOG/dB DOMAIN first or LINEAR domain, or
    // what if knots[j] are the B-spline CONTROL POINTS (inverse filtered!) vs sample values?
    // Wait: at db=-40, gt=0x3f984ff0; check our exact 15 oracle points against EVERY knot/spline formula!
    double dbs[15] = {-52,-46,-40,-34,-32.5,-28,-22,-16,-12,-10,-4,2,8,14,20};
    uint32_t orc[15] = {0x3fa4e55f,0x3fa352b2,0x3f984ff0,0x3f7bd62e,0x3f6b70b9,
                        0x3f3854d4,0x3ef4df94,0x3e9750a8,0x3e5e2438,0x3e41d762,
                        0x3e0fec16,0x3dfcc018,0x3df7bca8,0x3df7bca8,0x3df7bca8};

    // Wait: test ALL 8 knot formulas x ALL B-spline evaluation formulas on these 15 exact hex values!
    for (int km = 0; km < 12; km++) {
        float kf[11];
        for (int j = 0; j < 11; j++) {
            double xdb_d = -100.0 + 12.0 * j;
            float  xdb_f = -100.0f + 12.0f * j;
            double gdb_d = (xdb_d > (double)thr) ? fmax(-slope_d * (xdb_d - (double)thr), (double)gr) : 0.0;
            float  gdb_f = (xdb_f > thr) ? fmaxf(-slope_f * (xdb_f - thr), gr) : 0.0f;
            float  gdb_f2 = (xdb_f > thr) ? fmaxf((thr - xdb_f) * slope_f, gr) : 0.0f;
            if (km == 0) kf[j] = (float)pow(10.0, (gdb_d + (double)mk) / 20.0);
            else if (km == 1) kf[j] = powf(10.0f, (gdb_f + mk) / 20.0f);
            else if (km == 2) kf[j] = powf(10.0f, (gdb_f + mk) * 0.05f);
            else if (km == 3) kf[j] = powf(10.0f, gdb_f * 0.05f) * powf(10.0f, mk * 0.05f);
            else if (km == 4) kf[j] = __exp10f((gdb_f + mk) * 0.05f);
            else if (km == 5) kf[j] = __exp10f((gdb_f + mk) / 20.0f);
            else if (km == 6) kf[j] = __exp10f(gdb_f * 0.05f) * __exp10f(mk * 0.05f);
            else if (km == 7) kf[j] = expf((gdb_f + mk) * 0.11512925464970229f);
            else if (km == 8) kf[j] = expf(gdb_f * 0.11512925464970229f) * expf(mk * 0.11512925464970229f);
            else if (km == 9) kf[j] = exp2f((gdb_f + mk) * 0.16609640474436812f);
            else if (km == 10) { float g = (float)pow(10.0, gdb_d/20.0); float m = (float)pow(10.0, (double)mk/20.0); kf[j] = g * m; }
            else {
                // Wait: what about double pow(10, gdb_d/20) * (float)pow(10, mk/20) -> no, check vDSP_vdbcon?
                // Check: float gdb = gdb_f2, pow(10.0, (gdb_f2 + mk)/20.0)
                kf[j] = (float)pow(10.0, ((double)gdb_f2 + (double)mk) / 20.0);
            }
        }
        // Check if spline evaluates in linear gain WITHOUT makeup, then multiplies by mk_lin AFTER spline?
        // Wait: (sum B_i * g_i) * mk_lin vs sum B_i * (g_i * mk_lin)! TEST THAT TOO!
        for (int sm = 0; sm < 6; sm++) {
            int sum = 0, mx = 0; int d[15];
            float one = 1.0f;
            for (int i = 0; i < 15; i++) {
                float amp = (float)pow(10.0, dbs[i] / 20.0);
                float db; vDSP_vdbcon(&amp, 1, &one, &db, 1, 1, 1);
                if (db < -100.0f) db = -100.0f; if (db > 20.0f) db = 20.0f;
                float t = (db + 100.0f) * (1.0f / 12.0f);
                int k = (int)floorf(t); if (k < 0) k = 0; if (k >= 10) k = 9;
                float u = t - (float)k;
                int i0 = k > 0 ? k - 1 : 0, i1 = k, i2 = k + 1, i3 = k + 2 <= 10 ? k + 2 : 10;
                float c0=kf[i0], c1=kf[i1], c2=kf[i2], c3=kf[i3];
                float gt;
                if (sm == 0) {
                    float a3 = ((c3 - c0) + 3.0f*(c1 - c2)) / 6.0f;
                    float a2 = 0.5f * (c0 - 2.0f*c1 + c2);
                    float a1 = 0.5f * (c2 - c0);
                    float a0 = (c0 + 4.0f*c1 + c2) / 6.0f;
                    gt = fmaf(fmaf(fmaf(a3, u, a2), u, a1), u, a0);
                } else if (sm == 1) {
                    // Without /6 on a0..a3, using *(1/6)
                    float a3 = (-c0 + 3.0f*c1 - 3.0f*c2 + c3) * (1.0f / 6.0f);
                    float a2 = 0.5f * (c0 - 2.0f*c1 + c2);
                    float a1 = 0.5f * (c2 - c0);
                    float a0 = (c0 + 4.0f*c1 + c2) * (1.0f / 6.0f);
                    gt = fmaf(fmaf(fmaf(a3, u, a2), u, a1), u, a0);
                } else if (sm == 2) {
                    // Non-FMA Horner with /6
                    float a3 = ((c3 - c0) + 3.0f*(c1 - c2)) / 6.0f;
                    float a2 = 0.5f * (c0 - 2.0f*c1 + c2);
                    float a1 = 0.5f * (c2 - c0);
                    float a0 = (c0 + 4.0f*c1 + c2) / 6.0f;
                    gt = ((a3 * u + a2) * u + a1) * u + a0;
                } else if (sm == 3) {
                    // a0 = c1 + (c0 - 2*c1 + c2)/6.0f ! (GUARANTEES a0 == c when c0=c1=c2=c!!)
                    float d2 = c0 - 2.0f*c1 + c2;
                    float a3 = ((c3 - c0) + 3.0f*(c1 - c2)) / 6.0f;
                    float a2 = 0.5f * d2;
                    float a1 = 0.5f * (c2 - c0);
                    float a0 = c1 + d2 / 6.0f;
                    gt = fmaf(fmaf(fmaf(a3, u, a2), u, a1), u, a0);
                } else if (sm == 4) {
                    // double precision coeffs cast to float, then FMA Horner
                    double d0=c0, d1=c1, d2=c2, d3=c3;
                    float a3 = (float)((-d0 + 3.0*d1 - 3.0*d2 + d3) / 6.0);
                    float a2 = (float)(0.5 * (d0 - 2.0*d1 + d2));
                    float a1 = (float)(0.5 * (d2 - d0));
                    float a0 = (float)((d0 + 4.0*d1 + d2) / 6.0);
                    gt = fmaf(fmaf(fmaf(a3, u, a2), u, a1), u, a0);
                } else {
                    // standard basis with (1-u)^3/6, etc., float
                    float om = 1.0f - u;
                    float u2 = u * u, u3 = u2 * u;
                    float b0 = (om * om * om) / 6.0f;
                    float b1 = (3.0f*u3 - 6.0f*u2 + 4.0f) / 6.0f;
                    float b2 = (-3.0f*u3 + 3.0f*u2 + 3.0f*u + 1.0f) / 6.0f;
                    float b3 = u3 / 6.0f;
                    gt = b0*c0 + b1*c1 + b2*c2 + b3*c3;
                }
                d[i] = (int)(f2u(gt) - orc[i]);
                int ad = d[i] < 0 ? -d[i] : d[i];
                sum += ad; if (ad > mx) mx = ad;
            }
            if (sum <= 8) {
                printf("km=%2d sm=%d | sum=%2d max=%d | [", km, sm, sum, mx);
                for (int i = 0; i < 15; i++) printf("%+d%s", d[i], i<14?",":"]\n");
            }
        }
    }
}
