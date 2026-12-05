
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

void check_vdsp_conv_breaks(void) {
    float w48[48], w48_rev[48];
    for (int i = 0; i < 48; i++) w48[i] = (float)sin(M_PI * (double)(i + 1) / 49.0);
    float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    for (int i = 0; i < 48; i++) w48_rev[47 - i] = w48[i];

    float mk = powf(10.0f, 0.6999993f / 20.0f);
    float in[47 + 512];
    for (int i = 0; i < 47 + 512; i++) in[i] = mk;
    float out[512];
    printf("vDSP_conv(P=48) constant mk=0x%08x by N:\n", f2u(mk));
    int Ns[] = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128};
    for (int j = 0; j < 11; j++) {
        int N = Ns[j];
        vDSP_conv(in, 1, w48_rev, 1, out, 1, N, 48);
        printf("  N=%3d: out[0]=0x%08x out[N-1]=0x%08x\n", N, f2u(out[0]), f2u(out[N-1]));
    }
    // Now check vDSP_conv(P=24) and vDSP_conv(P=12) and vDSP_conv(P=14) with IC=4!
    float h12[12], h12_rev[12];
    for (int i = 0; i < 12; i++) h12[i] = (float)sin(M_PI * (double)(i + 1) / 13.0);
    vDSP_sve(h12, 1, &sw, 12); vDSP_vsdiv(h12, 1, &sw, h12, 1, 12);
    for (int i = 0; i < 12; i++) h12_rev[11 - i] = h12[i];
    printf("vDSP_conv(P=12) constant mk by N:\n");
    for (int j = 0; j < 11; j++) {
        int N = Ns[j];
        vDSP_conv(in, 1, h12_rev, 1, out, 1, N, 12);
        printf("  N=%3d: out[0]=0x%08x out[N-1]=0x%08x\n", N, f2u(out[0]), f2u(out[N-1]));
    }
    // Also check vDSP_desamp and vDSP_vlint!
    float idx[512];
    for (int i = 0; i < 512; i++) idx[i] = (float)i * 0.25f;
    printf("vDSP_vlint constant mk by N:\n");
    for (int j = 0; j < 11; j++) {
        int N = Ns[j];
        vDSP_vlint(in, idx, 1, out, 1, N, 512);
        printf("  N=%3d: out[0]=0x%08x out[N-1]=0x%08x\n", N, f2u(out[0]), f2u(out[N-1]));
    }
}
