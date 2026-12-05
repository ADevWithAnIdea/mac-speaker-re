
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

void check_single_term(void) {
    double us[9] = {0.1, 0.25, 0.5, 0.501, 0.502, 0.503, 0.504, 0.75, 0.9};
    uint32_t orc[9] = {0x3f7ffa8d, 0x3f7faadf, 0x3f7d56f4, 0x3f7d52dd, 0x3f7d4ebf,
                       0x3f7d4a9f, 0x3f7d467b, 0x3f770578, 0x3f707c25};
    float one = 1.0f;
    float c3 = (float)pow(10.0, -6.0 / 20.0); // 0x3f004ddb
    float c3_pf = powf(10.0f, -6.0f / 20.0f);
    printf("c3_f64=0x%08x c3_powf=0x%08x\n", f2u(c3), f2u(c3_pf));

    for (int dm = 0; dm < 4; dm++) {
        for (int tm = 0; tm < 4; tm++) {
            for (int em = 0; em < 6; em++) {
                int sum = 0; int d[9];
                for (int i = 0; i < 9; i++) {
                    double db_in = -40.0 + 12.0 * us[i];
                    float amp = (float)pow(10.0, db_in / 20.0);
                    float db;
                    if (dm == 0) vDSP_vdbcon(&amp, 1, &one, &db, 1, 1, 1);
                    else if (dm == 1) db = 20.0f * log10f(amp);
                    else if (dm == 2) { float p = amp * amp; vDSP_vdbcon(&p, 1, &one, &db, 1, 1, 0); } // power dB = 10*log10(amp^2)!
                    else { float l; int n = 1; vvlog10f(&l, &amp, &n); db = 20.0f * l; }

                    float t;
                    if (tm == 0) t = (db + 100.0f) * (1.0f / 12.0f);
                    else if (tm == 1) t = (db + 100.0f) / 12.0f;
                    else if (tm == 2) t = fmaf(db, 1.0f / 12.0f, 100.0f / 12.0f);
                    else t = (db - (-100.0f)) * 0.0833333358f;
                    int k = (int)floorf(t);
                    float u = t - (float)k;
                    float g;
                    float a3 = (c3 - 1.0f) / 6.0f;
                    float a3m = (c3 - 1.0f) * (1.0f / 6.0f);
                    if (em == 0) g = fmaf(fmaf(fmaf(a3, u, 0.0f), u, 0.0f), u, 1.0f);
                    else if (em == 1) g = ((a3 * u) * u) * u + 1.0f;
                    else if (em == 2) g = fmaf(a3, u * u * u, 1.0f);
                    else if (em == 3) g = fmaf(a3m, u * u * u, 1.0f);
                    else if (em == 4) {
                        float om = 1.0f - u;
                        float u2 = u*u, u3 = u2*u;
                        float b0 = (om*om*om)/6.0f;
                        float b1 = (3.0f*u3 - 6.0f*u2 + 4.0f)/6.0f;
                        float b2 = (-3.0f*u3 + 3.0f*u2 + 3.0f*u + 1.0f)/6.0f;
                        float b3 = u3/6.0f;
                        g = b0 + b1 + b2 + b3*c3;
                    } else {
                        float u2 = u*u, u3 = u2*u;
                        float b0 = (1.0f - u)*(1.0f - u)*(1.0f - u);
                        float b1 = 3.0f*u3 - 6.0f*u2 + 4.0f;
                        float b2 = -3.0f*u3 + 3.0f*u2 + 3.0f*u + 1.0f;
                        g = (b0 + b1 + b2 + u3 * c3) / 6.0f;
                    }
                    d[i] = (int)(f2u(g) - orc[i]);
                    sum += (d[i] < 0 ? -d[i] : d[i]);
                }
                if (sum <= 2) {
                    printf("dm=%d tm=%d em=%d | sum=%d | [%+d,%+d,%+d,%+d,%+d,%+d,%+d,%+d,%+d]\n",
                           dm, tm, em, sum, d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7],d[8]);
                }
            }
        }
    }
}
