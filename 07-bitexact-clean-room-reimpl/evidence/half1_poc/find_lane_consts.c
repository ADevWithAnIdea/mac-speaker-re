#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void scan_bs(int bs, const char *fn) {
    FILE *fp = fopen(fn, "rb");
    float raw[1024]; fread(raw, sizeof(float), 1024, fp); fclose(fp);
    float ref[512]; for (int i=0;i<512;i++) ref[i] = raw[i*2];

    float g1 = from_bits(0x3f004dcf);
    double rd = exp(-1.0 / 80.0);
    int nblk = 0;
    for (int blk = bs; blk + bs <= 320; blk += bs) nblk++;

    printf("\n=== Scanning exact (c_yp, c_g) per lane for bs=%d (%d blocks) ===\n", bs, nblk);
    for (int k = 0; k < bs; k++) {
        float r_nom = (float)pow(rd, k + 1);
        float cg_nom = (float)((1.0 - pow(rd, k + 1)) * (double)g1);
        uint32_t ur = bits(r_nom), ucg = bits(cg_nom);
        int best_nf = 999, best_fma = 999;
        int b_dr=0, b_dc=0, f_dr=0, f_dc=0;
        for (int dr = -12; dr <= 12; dr++) {
            float rk = from_bits(ur + dr);
            for (int dc = -12; dc <= 12; dc++) {
                float cgk = from_bits(ucg + dc);
                int dnf = 0, dfma = 0;
                for (int blk = bs; blk + bs <= 320; blk += bs) {
                    float yp = ref[blk - 1], yt = ref[blk + k];
                    if (bits(rk * yp + cgk) != bits(yt)) dnf++;
                    if (bits(fmaf(rk, yp, cgk)) != bits(yt)) dfma++;
                }
                if (dnf < best_nf) { best_nf = dnf; b_dr = dr; b_dc = dc; }
                if (dfma < best_fma) { best_fma = dfma; f_dr = dr; f_dc = dc; }
            }
        }
        printf("  lane %d: nom_r=%#x nom_cg=%#x | best_nonfma=%2d/%d (dr=%+d,dc=%+d) | best_fma=%2d/%d (dr=%+d,dc=%+d)\n",
               k, ur, ucg, best_nf, nblk, b_dr, b_dc, best_fma, nblk, f_dr, f_dc);
    }
}

int main(void) {
    scan_bs(4, "pg6_bs4_512.f32");
    scan_bs(8, "pg6_bs8_512.f32");
    return 0;
}
