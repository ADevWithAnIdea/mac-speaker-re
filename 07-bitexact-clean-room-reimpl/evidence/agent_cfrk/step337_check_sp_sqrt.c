#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
int main(void) {
    float w0 = (float)(2.0 * M_PI * 7000.0 / 48000.0);
    float cw = cosf(w0), sw = sinf(w0);
    float sp0 = sqrtf(0.5f * (1.0f - sqrtf(0.5f))); // sin(pi/8)
    float sp1 = sqrtf(0.5f * (1.0f + sqrtf(0.5f))); // sin(3*pi/8)
    float sps[2] = {sp0, sp1};
    for (int k = 0; k < 2; k++) {
        float sp = sps[k];
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ((1.0f - a1) + a2) * 0.25f;
        printf("k=%d: sp=0x%08x b0=0x%08x a1=0x%08x a2=0x%08x\n", k, f2u(sp), f2u(b0), f2u(a1), f2u(a2));
    }
    return 0;
}
