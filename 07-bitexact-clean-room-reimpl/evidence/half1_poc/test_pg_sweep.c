#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    FILE *fp = fopen("volt_pg6.f32", "rb");
    float raw[2048]; fread(raw, sizeof(float), 2048, fp); fclose(fp);
    float ref[1024]; for (int i = 0; i < 1024; i++) ref[i] = raw[i*2];

    float g0 = 1.0f, g1 = (float)pow(10.0, -6.0 / 20.0);
    // Test 3 ramp generators: vDSP_vgen(512), vDSP_vramp(step=(g1-g0)/511), vDSP_vramp(step=(g1-g0)/512)
    float ramp_vgen[1024], ramp_vramp511[1024], ramp_vramp512[1024];
    vDSP_vgen(&g0, &g1, ramp_vgen, 1, 512);
    float s511 = (g1 - g0) / 511.0f, s512 = (g1 - g0) / 512.0f;
    vDSP_vramp(&g0, &s511, ramp_vramp511, 1, 512);
    vDSP_vramp(&g0, &s512, ramp_vramp512, 1, 512);
    for (int i = 512; i < 1024; i++) {
        ramp_vgen[i] = ramp_vramp511[i] = ramp_vramp512[i] = g1;
    }

    float r0 = expf(-1.0f / 80.0f);
    uint32_t ur0 = bits(r0);
    float b0 = 1.0f - r0;
    uint32_t ub0 = bits(b0);

    // Check deq22 first 16 samples at dr=0, db=0
    {
        float f[5] = { b0, 0, 0, -r0, 0 };
        float x[514], y[514];
        x[0] = x[1] = 1.0f; y[0] = y[1] = 1.0f;
        memcpy(x + 2, ramp_vgen, 512 * sizeof(float));
        vDSP_deq22(x, 1, f, y, 1, 512);
        printf("vDSP_deq22(f32) first 16 ulps vs ref:\n  ");
        for (int i = 0; i < 16; i++) printf("%+2d ", (int)bits(y[i+2]) - (int)bits(ref[i]));
        printf("\n");
    }

    // Sweep dr, db in [-10..10] for vDSP_biquad AND vDSP_deq22 AND scalar FMA/no-FMA on ramp_vgen & ramp_vramp511
    float *ramps[2] = { ramp_vgen, ramp_vramp511 };
    const char *rnames[2] = { "vgen", "vramp511" };
    for (int ri = 0; ri < 2; ri++) {
        int best_bq = 99999, best_dq = 99999, best_sc = 99999;
        int bq_dr=0, bq_db=0, dq_dr=0, dq_db=0, sc_dr=0, sc_db=0;
        for (int dr = -10; dr <= 10; dr++) {
            float rf = from_bits(ur0 + dr);
            for (int db = -10; db <= 10; db++) {
                float bf = from_bits(ub0 + db);
                // vDSP_deq22
                float f[5] = { bf, 0, 0, -rf, 0 };
                float x[514], y[514];
                x[0]=x[1]=1.0f; y[0]=y[1]=1.0f;
                memcpy(x+2, ramps[ri], 512*sizeof(float));
                vDSP_deq22(x, 1, f, y, 1, 512);
                int d = 0;
                for (int i = 0; i < 512; i++) if (bits(y[i+2]) != bits(ref[i])) d++;
                if (d < best_dq) { best_dq = d; dq_dr = dr; dq_db = db; }

                // vDSP_biquad
                double c[5] = { bf, 0, 0, -rf, 0 };
                vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(c, 1);
                float del[4] = {1,1,1,1}, out[512];
                vDSP_biquad(s, del, ramps[ri], 1, out, 1, 512);
                vDSP_biquad_DestroySetup(s);
                d = 0;
                for (int i = 0; i < 512; i++) if (bits(out[i]) != bits(ref[i])) d++;
                if (d < best_bq) { best_bq = d; bq_dr = dr; bq_db = db; }

                // Scalar FMA: st = fmaf(rf, st, bf * x) vs fmaf(bf, x, rf * st)
                float st = 1.0f; d = 0;
                for (int i = 0; i < 512; i++) {
                    st = fmaf(rf, st, bf * ramps[ri][i]);
                    if (bits(st) != bits(ref[i])) d++;
                }
                if (d < best_sc) { best_sc = d; sc_dr = dr; sc_db = db; }
            }
        }
        printf("ramp=%-8s | best vDSP_deq22=%3d/512 (dr=%+d,db=%+d) | best vDSP_biquad=%3d/512 (dr=%+d,db=%+d) | best scalar_fma=%3d/512 (dr=%+d,db=%+d)\n",
               rnames[ri], best_dq, dq_dr, dq_db, best_bq, bq_dr, bq_db, best_sc, sc_dr, sc_db);
    }
    return 0;
}
