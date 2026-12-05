#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint64_t dbits(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}

int main(void) {
    uint64_t rng = 0x123456789abcdefULL;
    for (int t = 0; t < 20; t++) {
        double a[3], f[3];
        for (int k = 0; k < 3; k++) { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; a[k] = (double)(int64_t)(rng>>11)*ldexp(1.0,-53)-0.5; }
        for (int k = 0; k < 3; k++) { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; f[k] = (double)(int64_t)(rng>>11)*ldexp(1.0,-53)-0.5; }
        double ref = 0;
        vDSP_dotprD(a, 1, f, 1, &ref, 3);
        double c_add = fma(a[2], f[2], a[0]*f[0] + a[1]*f[1]);
        double c_012 = fma(a[2], f[2], fma(a[1], f[1], a[0]*f[0]));
        double c_102 = fma(a[2], f[2], fma(a[0], f[0], a[1]*f[1]));
        double c_no3 = (a[0]*f[0] + a[1]*f[1]) + a[2]*f[2];
        if (dbits(ref) != dbits(c_add)) {
            printf("t=%d: ref=0x%016llx c_add=0x%016llx c_012=0x%016llx c_102=0x%016llx c_no3=0x%016llx\n",
                   t, (unsigned long long)dbits(ref), (unsigned long long)dbits(c_add),
                   (unsigned long long)dbits(c_012), (unsigned long long)dbits(c_102),
                   (unsigned long long)dbits(c_no3));
            // Also check fma(a[2], f[2], a[0]*f[0]) + a[1]*f[1] and fma(a[2], f[2], a[1]*f[1]) + a[0]*f[0]!
            double c_02_1 = fma(a[2], f[2], a[0]*f[0]) + a[1]*f[1];
            double c_12_0 = fma(a[2], f[2], a[1]*f[1]) + a[0]*f[0];
            printf("      c_02_1=0x%016llx c_12_0=0x%016llx\n",
                   (unsigned long long)dbits(c_02_1), (unsigned long long)dbits(c_12_0));
        }
    }
    return 0;
}
