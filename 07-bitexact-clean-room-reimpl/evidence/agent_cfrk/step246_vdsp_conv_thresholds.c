#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
int main(void) {
    float x[1024], h[64];
    for (int i=0;i<1024;i++) x[i] = (float)(0.25*sin(2.0*M_PI*10000.0*i/48000.0));
    for (int i=0;i<64;i++) h[i] = (float)(0.1*cos(0.3*i + 0.7));
    int bss[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 17, 32};
    for (int P=12; P<=52; P++) {
        float ref[64];
        for (int pos=0;pos<64;pos++) vDSP_conv(x+pos, 1, h+P-1, -1, ref+pos, 1, 1, P);
        printf("P=%2d:", P);
        for (int bi=1; bi<13; bi++) {
            int bs = bss[bi];
            float y[64];
            for (int pos=0;pos<64;pos+=bs) {
                int n = (pos+bs<=64)?bs:(64-pos);
                vDSP_conv(x+pos, 1, h+P-1, -1, y+pos, 1, n, P);
            }
            int d=0; for(int i=0;i<64;i++) if(f2u(y[i])!=f2u(ref[i])) d++;
            printf(" b%d=%d", bs, d>0?1:0);
        }
        printf("\n");
    }
    return 0;
}
