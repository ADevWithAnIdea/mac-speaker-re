#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static void run_bq(const double c[5], int bs, float out[512]) {
    vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(c, 1);
    float in[512]={0}, dly[4]={0}; in[0]=1.0f;
    for (int i=0;i<512;i+=bs) {
        int m = (i+bs<=512)?bs:(512-i);
        vDSP_biquad(st, dly, in+i, 1, out+i, 1, m);
    }
    vDSP_biquad_DestroySetup(st);
}
static int cdiff(const float *a, const float *b) {
    int d=0; for(int i=0;i<512;i++) { uint32_t x,y; memcpy(&x,&a[i],4); memcpy(&y,&b[i],4); if(x!=y) d++; } return d;
}
int main(void) {
    double c_n2[5] = {1.74843585, -2.35965657, 0.899246693, -1.11079407, 0.398820162};
    double c_n1[5] = {1.15645838, -0.9926167, 0.0, -0.83615838, 0.0};
    int bss[7] = {1, 2, 3, 4, 7, 8, 512};
    float y512[512], y[512];
    printf("=== vDSP_biquad (1-ch) N2_6dB ===\n");
    run_bq(c_n2, 512, y512);
    for (int i=0;i<6;i++) { run_bq(c_n2, bss[i], y); printf("  bs=512 vs bs=%d: %d/512\n", bss[i], cdiff(y512, y)); }
    printf("=== vDSP_biquad (1-ch) N1_orig ===\n");
    run_bq(c_n1, 512, y512);
    for (int i=0;i<6;i++) { run_bq(c_n1, bss[i], y); printf("  bs=512 vs bs=%d: %d/512\n", bss[i], cdiff(y512, y)); }
    return 0;
}
