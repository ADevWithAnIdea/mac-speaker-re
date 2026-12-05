
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

void check_exp_fns(void) {
    float dbs[5] = {2.200002670288086f, -18.346782684326172f, 6.0f, 1.0f, -3.0f};
    uint32_t lo[5] = {0x3fa4e55f, 0x3df7bca7, 0x3fff64c2, 0x3f8f9e4d, 0x3f353bef};
    uint32_t hi[5] = {0x3fa4e560, 0x3df7bca8, 0x3fff64c3, 0x3f8f9e4d, 0x3f353bef};

    const char *names[14] = {
        "pow(10, db/20)",
        "powf(10, db/20)",
        "powf(10, db*0.05f)",
        "__exp10f(db/20)",
        "__exp10f(db*0.05f)",
        "expf(db * (float)(ln10/20))",
        "expf(db * 0.11512925f)",
        "expf(db * 0.115129255f)",
        "expf(db * (logf(10)/20))",
        "exp2f(db * (float)(log2(10)/20))",
        "exp2f(db * 0.16609640f)",
        "exp2f(db * (log2f(10)/20))",
        "vvpowf(10, db/20)",
        "vvexpf(db * ln10/20)",
    };
    for (int m = 0; m < 14; m++) {
        int ok = 1;
        uint32_t res[5];
        for (int i = 0; i < 5; i++) {
            float db = dbs[i], v = 0;
            if (m == 0) v = (float)pow(10.0, (double)db / 20.0);
            else if (m == 1) v = powf(10.0f, db / 20.0f);
            else if (m == 2) v = powf(10.0f, db * 0.05f);
            else if (m == 3) v = __exp10f(db / 20.0f);
            else if (m == 4) v = __exp10f(db * 0.05f);
            else if (m == 5) v = expf(db * (float)(log(10.0)/20.0));
            else if (m == 6) v = expf(db * 0.11512925f);
            else if (m == 7) v = expf(db * 0.115129255f);
            else if (m == 8) v = expf(db * (logf(10.0f) / 20.0f));
            else if (m == 9) v = exp2f(db * (float)(log2(10.0)/20.0));
            else if (m == 10) v = exp2f(db * 0.16609640f);
            else if (m == 11) v = exp2f(db * (log2f(10.0f) / 20.0f));
            else if (m == 12) { float ten = 10.0f, p = db / 20.0f; int n = 1; vvpowf(&v, &p, &ten, &n); }
            else if (m == 13) { float p = db * (float)(log(10.0)/20.0); int n = 1; vvexpf(&v, &p, &n); }
            res[i] = f2u(v);
            if (res[i] < lo[i] || res[i] > hi[i]) ok = 0;
        }
        printf("%-32s %s | diffs=[%+d,%+d,%+d,%+d,%+d]\n",
               names[m], ok ? "MATCH!" : "      ",
               (int)(res[0]-lo[0]), (int)(res[1]-lo[1]), (int)(res[2]-lo[2]), (int)(res[3]-lo[3]), (int)(res[4]-lo[4]));
    }
}
