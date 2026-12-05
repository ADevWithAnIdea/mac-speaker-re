#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

int main(void) {
    // Quick check of Slot 7 (type=2 HighShelf, f0=3648.625, f1=722.299, g=4.349729, N=1)
    // and Slot 16 (type=0 BandShelf, f0=356.1155, f1=450.3318, f2=1806.108, f3=3073.504, g=-4.365224)
    // First, let's check powf(10.0f, 0.05f*g) vs powf(10.0f, g/20.0f) impact on Tone3 system_sounds!
    printf("Testing 0.05f vs /20.0f difference on sample gains:\n");
    float gs[] = {1.46757f, -2.2472f, -6.0782f, 4.349729f, -4.365224f, 6.0f, 12.0f};
    for (int i = 0; i < 7; i++) {
        float a = powf(10.0f, fabsf(gs[i]) / 20.0f);
        float b = powf(10.0f, fabsf(gs[i]) * 0.05f);
        printf("  g=%+8.4f: dULP(a, b) = %+d\n", gs[i], ulpd(a, b));
    }
    return 0;
}
