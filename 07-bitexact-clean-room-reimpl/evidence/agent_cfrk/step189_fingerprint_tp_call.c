#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static void test_sig(const char *name, const float x37[12], const float H[12],
                     int f_stride, int c_stride, int P, int lead_z, int use_conv_4x) {
    float Hp[32] = {0}, Hrev[32] = {0};
    for (int m = 0; m < 12; m++) Hp[lead_z + m] = H[m];
    for (int m = 0; m < P; m++) Hrev[m] = Hp[P - 1 - m];

    /* 1. Test pos = 205..220 at N=512 (full x37) */
    uint32_t p_full[16];
    for (int d = 0; d < 16; d++) {
        int pos = 205 + d;
        if (!use_conv_4x) {
            float pad[560] = {0}, out[2200] = {0};
            for (int m = 0; m < 12; m++) pad[(P - 1) + pos - (lead_z + m)] = x37[m];
            if (f_stride == -1)
                vDSP_conv(pad, 1, Hp + P - 1, -1, out, (vDSP_Stride)c_stride, 512, (vDSP_Length)P);
            else
                vDSP_conv(pad, 1, Hrev, +1, out, (vDSP_Stride)c_stride, 512, (vDSP_Length)P);
            p_full[d] = f2u(out[pos * c_stride]);
        } else {
            /* 4x zero-stuffed buffer (N=4*512, P=48) */
            float pad[4*560] = {0}, out[4*560] = {0}, H48[48] = {0};
            for (int m = 0; m < 12; m++) H48[4*m + 3] = H[m];
            for (int m = 0; m < 12; m++) pad[47 + 4*pos - 4*m] = x37[m];
            vDSP_conv(pad, 1, H48 + 47, -1, out, 1, 4*512, 48);
            p_full[d] = f2u(out[4*pos + 3]);
        }
    }

    /* 2. Test bs = 1, 4, 8, 15, 16, 512 at pos=205 (loc = 205 % bs) */
    int bss[6] = {1, 4, 8, 15, 16, 512};
    uint32_t p_bs[6];
    for (int bi = 0; bi < 6; bi++) {
        int bs = bss[bi];
        int loc = 205 % bs;
        if (!use_conv_4x) {
            float pad[560] = {0}, out[2200] = {0};
            for (int m = 0; m < 12; m++) pad[(P - 1) + loc - (lead_z + m)] = x37[m];
            if (f_stride == -1)
                vDSP_conv(pad, 1, Hp + P - 1, -1, out, (vDSP_Stride)c_stride, (vDSP_Length)bs, (vDSP_Length)P);
            else
                vDSP_conv(pad, 1, Hrev, +1, out, (vDSP_Stride)c_stride, (vDSP_Length)bs, (vDSP_Length)P);
            p_bs[bi] = f2u(out[loc * c_stride]);
        } else {
            float pad[4*560] = {0}, out[4*560] = {0}, H48[48] = {0};
            for (int m = 0; m < 12; m++) H48[4*m + 3] = H[m];
            for (int m = 0; m < 12; m++) pad[47 + 4*loc - 4*m] = x37[m];
            vDSP_conv(pad, 1, H48 + 47, -1, out, 1, (vDSP_Length)(4*bs), 48);
            p_bs[bi] = f2u(out[4*loc + 3]);
        }
    }

    /* 3. Test 3-tap m=4,5,6 at N=1, N=512@205, N=512@212! */
    float x3[12] = {0}; x3[4]=x37[4]; x3[5]=x37[5]; x3[6]=x37[6];
    uint32_t t3_1 = 0, t3_205 = 0, t3_212 = 0;
    if (!use_conv_4x) {
        float pad[560]={0}, out[2200]={0};
        for (int m=0;m<12;m++) pad[(P-1)+0-(lead_z+m)] = x3[m];
        if (f_stride==-1) vDSP_conv(pad,1,Hp+P-1,-1,out,c_stride,1,P);
        else vDSP_conv(pad,1,Hrev,+1,out,c_stride,1,P);
        t3_1 = f2u(out[0]);
        memset(pad,0,sizeof(pad));
        for (int m=0;m<12;m++) pad[(P-1)+205-(lead_z+m)] = x3[m];
        if (f_stride==-1) vDSP_conv(pad,1,Hp+P-1,-1,out,c_stride,512,P);
        else vDSP_conv(pad,1,Hrev,+1,out,c_stride,512,P);
        t3_205 = f2u(out[205*c_stride]);
        memset(pad,0,sizeof(pad));
        for (int m=0;m<12;m++) pad[(P-1)+212-(lead_z+m)] = x3[m];
        if (f_stride==-1) vDSP_conv(pad,1,Hp+P-1,-1,out,c_stride,512,P);
        else vDSP_conv(pad,1,Hrev,+1,out,c_stride,512,P);
        t3_212 = f2u(out[212*c_stride]);
    }

    printf("%-24s | pos205..220: ", name);
    for (int d=0;d<16;d++) printf("%x", p_full[d]&0xf);
    printf(" (212-205=%+d) | bs[1,4,8,15,16,512]=%x%x%x%x%x%x | 3tap(1,205,212): %+d,%+d\n",
           (int)p_full[7]-(int)p_full[0],
           p_bs[0]&0xf, p_bs[1]&0xf, p_bs[2]&0xf, p_bs[3]&0xf, p_bs[4]&0xf, p_bs[5]&0xf,
           (int)t3_1-(int)t3_205, (int)t3_212-(int)t3_205);
}

int main(void) {
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    float buf13[13]; fseek(f, 37 * 52, SEEK_SET); fread(buf13, 4, 13, f); fclose(f);
    float x37[12]; for (int m = 0; m < 12; m++) x37[m] = buf13[m];
    const float H[12] = {
        -0.008985052f,  0.016120173f, -0.028804940f,  0.051531751f,
        -0.110726977f,  1.052304268f,  0.148649097f, -0.064348511f,
         0.035940055f, -0.021273397f,  0.011891911f,  0.001849819f
    };
    printf("ORACLE TARGET            | pos205..220: 7x(lo) 4x(hi@4..7) 5x(lo) (212-205=+2) | bs: 1..15 hi, 16..512 lo (1-205=+3) | 3tap: 1-205=+2, 212-205=+2\n");
    test_sig("conv F=-1 C=1 P=12",    x37, H, -1, 1, 12, 0, 0);
    test_sig("conv F=+1 C=1 P=12",    x37, H, +1, 1, 12, 0, 0);
    test_sig("conv F=-1 C=4 P=12",    x37, H, -1, 4, 12, 0, 0);
    test_sig("conv F=+1 C=4 P=12",    x37, H, +1, 4, 12, 0, 0);
    test_sig("conv F=-1 C=1 P=16 t0", x37, H, -1, 1, 16, 0, 0);
    test_sig("conv F=+1 C=1 P=16 t0", x37, H, +1, 1, 16, 0, 0);
    test_sig("conv F=-1 C=1 P=16 l4", x37, H, -1, 1, 16, 4, 0);
    test_sig("conv F=+1 C=1 P=16 l4", x37, H, +1, 1, 16, 4, 0);
    test_sig("conv F=-1 C=1 P=16 l2", x37, H, -1, 1, 16, 2, 0);
    test_sig("conv F=+1 C=1 P=16 l2", x37, H, +1, 1, 16, 2, 0);
    test_sig("conv 4x zero-stuff 48", x37, H, -1, 1, 48, 0, 1);
    return 0;
}
