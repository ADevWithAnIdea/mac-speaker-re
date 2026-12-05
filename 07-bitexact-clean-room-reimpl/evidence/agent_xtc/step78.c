
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL; posix_memalign(&p, 4096, (n + 128)*4); memset(p, 0, (n + 128)*4);
    return (float *)p;
}

void test_delay47(const float *ref_d47) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024]; DSPSplitComplex O = {o512r, o512i}; float sc = 1.0f/1024.0f;

    /* Test 6 ways of computing linear phase at delay=47! */
    const char *names[] = {
        "0: f64 ang = -2*pi*k*47/1024 -> (float)cos/sin",
        "1: f32 ang = -2*pi*k*47/1024 -> cosf/sinf",
        "2: f32 dphi = -2*pi*47/1024; ang = k*dphi -> cosf/sinf",
        "3: f32 ang = -2*pi*(k*47/1024) -> cosf/sinf",
        "4: f32 vramp(0, dphi, ang, 512) -> vvcosf/vvsinf",
        "5: f32 ang = fmod(-2*pi*k*47/1024, 2*pi) -> cosf/sinf",
        "6: f64 delay = 47.0 + 3.814697265625e-6 (47 + 2^-18!)",
        "7: f32 delay_f = (float)(47.0 / 48000.0) * 48000.0f",
    };
    for (int m = 0; m < 8; m++) {
        r512[0] = 1.0f; i512[0] = -1.0f; /* (-1)^47 = -1 */
        float dphi_f = -2.0f * (float)M_PI * 47.0f / 1024.0f;
        float angs[512]; float zero=0.0f; vDSP_vramp(&zero, &dphi_f, angs, 1, 512);
        for (int k = 1; k < 512; k++) {
            if (m == 0) { double a = -2.0*M_PI*k*47.0/1024.0; r512[k]=(float)cos(a); i512[k]=(float)sin(a); }
            else if (m == 1) { float a = -2.0f*(float)M_PI*(float)k*47.0f/1024.0f; r512[k]=cosf(a); i512[k]=sinf(a); }
            else if (m == 2) { float a = (float)k * dphi_f; r512[k]=cosf(a); i512[k]=sinf(a); }
            else if (m == 3) { float a = -2.0f*(float)M_PI*((float)k*47.0f/1024.0f); r512[k]=cosf(a); i512[k]=sinf(a); }
            else if (m == 4) { r512[k] = cosf(angs[k]); i512[k] = sinf(angs[k]); }
            else if (m == 5) { double a = -2.0*M_PI*k*47.0/1024.0; r512[k]=cosf((float)a); i512[k]=sinf((float)a); }
            else if (m == 6) { double a = -2.0*M_PI*k*(47.0 + 3.814697265625e-6)/1024.0; r512[k]=(float)cos(a); i512[k]=(float)sin(a); }
            else if (m == 7) { float ds = (float)(47.0/48000.0)*48000.0f; double a = -2.0*M_PI*k*ds/1024.0; r512[k]=(float)cos(a); i512[k]=(float)sin(a); }
        }
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        printf("  %-56s | h[46]=%+.3e h[47]=%.7f h[48]=%+.3e | max_d=%.2e\n",
               names[m], h1k[46], h1k[47], h1k[48], fmaxf(fabsf(h1k[46]-ref_d47[46]), fabsf(h1k[48]-ref_d47[48])));
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
