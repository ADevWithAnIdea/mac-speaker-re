#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double G[40960];

int main(void) {
    FILE *fp = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/G_bs1.f64", "rb");
    fread(G, sizeof(double), 40960, fp);
    fclose(fp);

    /* Measure exact slopes and min/max of oracle triangle wave in [28000..40960] */
    double mn = 1e9, mx = -1e9; int imn=0, imx=0;
    for (int i = 29000; i < 40960; i++) {
        if (G[i] < mn) { mn = G[i]; imn = i; }
        if (G[i] > mx) { mx = G[i]; imx = i; }
    }
    printf("Oracle triangle [29000..40960]: min=%.9f @ %d, max=%.9f @ %d\n", mn, imn, mx, imx);
    printf("  slope down (31000..33000): %.10e (%.3f * 2^-24)\n", (G[33000]-G[31000])/2000.0, (G[33000]-G[31000])/2000.0 * ldexp(1.0, 24));
    printf("  slope up   (35500..38500): %.10e (%.3f * 2^-24)\n", (G[38500]-G[35500])/3000.0, (G[38500]-G[35500])/3000.0 * ldexp(1.0, 24));

    /* Test Q = 0.642, 20 Hz with scalar TDF-II AND with vDSP_biquadm (bs=1)! */
    double K = tan(M_PI * 20.0 / 48000.0), d = 1.0 + K/0.642 + K*K;
    float b0 = (float)(K*K/d), a1 = (float)(2*(K*K-1)/d), a2 = (float)((1-K/0.642+K*K)/d);
    float b1 = 2*b0, b2 = b0;
    float z1 = 1.0f - b0, z2 = b2 - a2, x_lo = 0.251188643150958f;
    double ysim[40960];
    for (int i = 8192; i < 40960; i++) {
        float xv = (i < 24576) ? x_lo : 1.0f;
        float y = fmaf(b0, xv, z1);
        z1 = fmaf(-a1, y, fmaf(b1, xv, z2));
        z2 = fmaf(b2, xv, -a2 * y);
        ysim[i] = y;
    }
    double smn = 1e9, smx = -1e9; int simn=0, simx=0;
    for (int i = 29000; i < 40960; i++) {
        if (ysim[i] < smn) { smn = ysim[i]; simn = i; }
        if (ysim[i] > smx) { smx = ysim[i]; simx = i; }
    }
    printf("Q=0.642 20Hz sim: min=%.9f @ %d, max=%.9f @ %d\n", smn, simn, smx, simx);
    for (int i = 28672; i < 40960; i += 1024) {
        printf("  i=%5d: sim=%.9f  ora=%.9f\n", i, ysim[i], G[i]);
    }
    printf("  sim slopes: d1=%.3f*2^-24  d2=%.3f*2^-24\n",
           (ysim[31000]-ysim[30000])/1000.0*ldexp(1.0,24),
           (ysim[35000]-ysim[34000])/1000.0*ldexp(1.0,24));
    return 0;
}
