
#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
void chk_vdb(void) {
    float a[512], d1[512], dn[512], one = 1.0f;
    for (int i = 0; i < 512; i++) a[i] = 1e-4f + (float)i * 0.0019f;
    vDSP_vdbcon(a, 1, &one, dn, 1, 512, 1);
    int diffs = 0;
    for (int i = 0; i < 512; i++) {
        vDSP_vdbcon(a + i, 1, &one, d1 + i, 1, 1, 1);
        if (memcmp(&d1[i], &dn[i], 4) != 0) diffs++;
    }
    printf("vDSP_vdbcon N=1 vs N=512 diffs: %d/512\n", diffs);
}
