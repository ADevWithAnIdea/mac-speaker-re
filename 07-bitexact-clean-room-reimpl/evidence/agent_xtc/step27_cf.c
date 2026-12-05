
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void cmp(const char *name, const float *ref, const float *pred, int n) {
    int diffs = 0, max_ulp = 0;
    float mx = 0;
    int first_i = -1;
    for (int i = 0; i < n; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &pred[i], 4);
        if (ua != ub) {
            diffs++;
            if (first_i < 0) first_i = i;
            if ((ua >> 31) == (ub >> 31)) {
                int u = abs((int)ua - (int)ub);
                if (u > max_ulp) max_ulp = u;
            }
            float d = fabsf(ref[i] - pred[i]); if (d > mx) mx = d;
        }
    }
    printf("  %-42s diffs=%4d/%d max_ulp=%4d max_abs=%.3e first=%d\n", name, diffs, n, max_ulp, mx, first_i);
}

void test_cf_blend(const float *ycf, const float *yold, const float *ynew) {
    float ramp_up[4801], ramp_dn[4801], pred[4801], t1[4801], t2[4801];
    float z = 0.0f, one = 1.0f, step = 1.0f / 4800.0f, mstep = -1.0f / 4800.0f;

    /* 1. vDSP_vramp(0, 1/4800, 4801) and (1-g)*yold + g*ynew */
    vDSP_vramp(&z, &step, ramp_up, 1, 4801);
    for (int i = 0; i < 4801; i++) ramp_dn[i] = 1.0f - ramp_up[i];
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 4801);
    vDSP_vmul(ynew, 1, ramp_up, 1, t2, 1, 4801);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 4801);
    cmp("1. vramp(4801) (1-g)*old + g*new", ycf, pred, 4800);

    /* 2. vDSP_vramp(0, 1/4800) + vDSP_vramp(1, -1/4800) */
    vDSP_vramp(&one, &mstep, ramp_dn, 1, 4801);
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 4801);
    vDSP_vmul(ynew, 1, ramp_up, 1, t2, 1, 4801);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 4801);
    cmp("2. vramp_up + vramp_dn", ycf, pred, 4800);

    /* 3. vDSP_vgen(0, 1, 4801) */
    vDSP_vgen(&z, &one, ramp_up, 1, 4801);
    vDSP_vgen(&one, &z, ramp_dn, 1, 4801);
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 4801);
    vDSP_vmul(ynew, 1, ramp_up, 1, t2, 1, 4801);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 4801);
    cmp("3. vgen(4801) up + dn", ycf, pred, 4800);

    /* 4. vDSP_vramp(0, 1/4800, 4801) + vDSP_vma(ynew, ramp_up, t1) */
    for (int i = 0; i < 4801; i++) ramp_dn[i] = 1.0f - ramp_up[i];
    vDSP_vramp(&z, &step, ramp_up, 1, 4801);
    for (int i = 0; i < 4801; i++) ramp_dn[i] = 1.0f - ramp_up[i];
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 4801);
    vDSP_vma(ynew, 1, ramp_up, 1, t1, 1, pred, 1, 4801);
    cmp("4. vramp(4801) vma(new, g, old*(1-g))", ycf, pred, 4800);

    /* 5. Block-wise vDSP_vrampmul(ynew, &gu, &step) + vDSP_vrampmul(yold, &gd, &mstep) */
    float gu = 0.0f, gd = 1.0f;
    for (int pos = 0; pos < 4800; pos += 512) {
        int n = (4800 - pos) < 512 ? (4800 - pos) : 512;
        vDSP_vrampmul(yold + pos, 1, &gd, &mstep, t1 + pos, 1, n);
        vDSP_vrampmul(ynew + pos, 1, &gu, &step, t2 + pos, 1, n);
        vDSP_vadd(t1 + pos, 1, t2 + pos, 1, pred + pos, 1, n);
    }
    cmp("5. block vrampmul(old)+vrampmul(new)", ycf, pred, 4800);

    /* 6. Single-call vDSP_vrampmul(4800) */
    gu = 0.0f; gd = 1.0f;
    vDSP_vrampmul(yold, 1, &gd, &mstep, t1, 1, 4800);
    vDSP_vrampmul(ynew, 1, &gu, &step, t2, 1, 4800);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 4800);
    cmp("6. single vrampmul(4800)", ycf, pred, 4800);

    /* 7. Exact float64 linear interpolation (1 - t/4800)*old + (t/4800)*new */
    for (int i = 0; i < 4800; i++) {
        double g = (double)i / 4800.0;
        pred[i] = (float)((1.0 - g) * (double)yold[i] + g * (double)ynew[i]);
    }
    cmp("7. f64 (1 - t/4800)*old + (t/4800)*new", ycf, pred, 4800);

    /* 8. f32 g = (float)i / 4800.0f */
    for (int i = 0; i < 4800; i++) {
        float g = (float)i / 4800.0f;
        pred[i] = (1.0f - g) * yold[i] + g * ynew[i];
    }
    cmp("8. f32 (i/4800.0f) linear", ycf, pred, 4800);

    /* 9. Block-wise vDSP_vramp(4801) where ramp_up[4800] -> test ONLY 0..511 (block 0) where there is NO drift! */
    printf("\n--- Block 0 ONLY (0..511) ---\n");
    vDSP_vramp(&z, &step, ramp_up, 1, 512);
    for (int i = 0; i < 512; i++) ramp_dn[i] = 1.0f - ramp_up[i];
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 512);
    vDSP_vmul(ynew, 1, ramp_up, 1, t2, 1, 512);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 512);
    cmp("blk0 vramp (1-g)*old + g*new", ycf, pred, 512);

    vDSP_vramp(&one, &mstep, ramp_dn, 1, 512);
    vDSP_vmul(yold, 1, ramp_dn, 1, t1, 1, 512);
    vDSP_vmul(ynew, 1, ramp_up, 1, t2, 1, 512);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 512);
    cmp("blk0 vramp_up + vramp_dn", ycf, pred, 512);

    for (int i = 0; i < 512; i++) {
        float g = ramp_up[i];
        pred[i] = yold[i] + g * (ynew[i] - yold[i]);
    }
    cmp("blk0 old + g*(new - old)", ycf, pred, 512);

    fflush(stdout);
}
