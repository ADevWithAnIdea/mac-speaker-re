
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>

void test_vrampmul_exact(void) {
    float ones[512], out[512];
    for (int i = 0; i < 512; i++) ones[i] = 1.0f;
    float step = 1.0f / 4800.0f;
    float start = 0.0f;
    printf("=== vDSP_vrampmul (in-place *Start update, N=512) ===\n");
    for (int blk = 0; blk < 10; blk++) {
        vDSP_vrampmul(ones, 1, &start, &step, out, 1, 512);
        for (int k = 0; k < 512; k++) {
            int t = blk * 512 + k;
            if (t == 511 || t == 512 || t == 1023 || t == 1024 || t == 2401 || t == 4607 || t == 4608 || t == 4799 || t == 4800) {
                printf("  t=%4d: g=%.9f err=%+.3e\n", t, out[k], (double)out[k] - (double)t/4800.0);
            }
        }
    }
    /* Also test vDSP_vrampmul going DOWN from 1.0f with step = -1.0f/4800.0f! */
    float step_dn = -1.0f / 4800.0f;
    float start_dn = 1.0f;
    printf("\n=== vDSP_vrampmul DOWN (1 - g_dn, N=512) ===\n");
    for (int blk = 0; blk < 10; blk++) {
        vDSP_vrampmul(ones, 1, &start_dn, &step_dn, out, 1, 512);
        for (int k = 0; k < 512; k++) {
            int t = blk * 512 + k;
            if (t == 511 || t == 512 || t == 1023 || t == 1024 || t == 2401 || t == 4607 || t == 4608 || t == 4799 || t == 4800) {
                float g = 1.0f - out[k];
                printf("  t=%4d: 1-gdn=%.9f err=%+.3e\n", t, g, (double)g - (double)t/4800.0);
            }
        }
    }
    /* Also test vDSP_vgen(0, 1, 4801) vs vDSP_vramp(0, 1/4800, 4801)! */
    float full[4801];
    float s0 = 0.0f;
    vDSP_vramp(&s0, &step, full, 1, 4801);
    printf("\n=== single vDSP_vramp(0, 1/4800, 4801) ===\n");
    int idxs[] = {511, 512, 1023, 1024, 2401, 4607, 4608, 4799, 4800};
    for (int j = 0; j < 9; j++) {
        int t = idxs[j];
        printf("  t=%4d: g=%.9f err=%+.3e\n", t, full[t], (double)full[t] - (double)t/4800.0);
    }
    fflush(stdout);
}
