#include <Accelerate/Accelerate.h>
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
static int count_diffs(const float *a, const float *b) {
    int d = 0; for (int i = 0; i < 512; i++) if (ulpd(a[i], b[i])) d++;
    return d;
}
static float step(float x, int d) {
    while (d > 0) { x = nextafterf(x, 1e30f); d--; }
    while (d < 0) { x = nextafterf(x, -1e30f); d++; }
    return x;
}

int main(void) {
    float ref[512], out[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/shelf32k_N2_6dB.f32", "rb");
    fread(ref, 4, 512, f); fclose(f);

    const double PId = 3.14159265358979323846;
    double wc = tan(PId * sqrt(6000.0 * 3000.0) / 48000.0);
    double G = pow(10.0, 6.0 / 20.0), gp = pow(G, 0.25), c = sqrt(2.0);
    double wz = wc / gp, wp = wc * gp, dp = 1.0 + c*wp + wp*wp;
    float cf[5] = {
        (float)(G*(1.0 + c*wz + wz*wz)/dp),
        (float)(G*2.0*(wz*wz - 1.0)/dp),
        (float)(G*(1.0 - c*wz + wz*wz)/dp),
        (float)(2.0*(wp*wp - 1.0)/dp),
        (float)((1.0 - c*wp + wp*wp)/dp)
    };

    /* 1. Print t=0..15 of TDF2_fma best (87/512) on shelf32k_N2_6dB! */
    float b87[5] = {1.74843585f, -2.35965657f, 0.899246693f, -1.11079407f, 0.398820162f};
    {
        float z1=0, z2=0;
        for (int i=0;i<512;i++) {
            float x=(i==0)?1.0f:0.0f;
            float y = fmaf(b87[0], x, z1);
            z1 = fmaf(-b87[3], y, fmaf(b87[1], x, z2));
            z2 = fmaf(-b87[4], y, b87[2]*x);
            out[i] = y;
        }
        printf("=== shelf32k_N2_6dB vs TDF2_fma (87/512) ===\n");
        for (int i=0;i<16;i++)
            printf("  t=%2d: ref=%+.9g  out=%+.9g  ulp=%+d\n", i, ref[i], out[i], ulpd(out[i], ref[i]));
        printf("  Where are the 87 diffs? First 20 indices: ");
        int cnt=0;
        for (int i=0;i<512 && cnt<20;i++) if (ulpd(out[i], ref[i])) { printf("%d(%+d) ", i, ulpd(out[i], ref[i])); cnt++; }
        printf("\n");
    }

    /* 2. Test DOUBLE-state TDF-II with f32 coeffs (±2 ULP)! */
    int best = 999; float bc[5]={0};
    for (int d0=-2;d0<=2;d0++)
    for (int d1=-2;d1<=2;d1++)
    for (int d2=-2;d2<=2;d2++)
    for (int d3=-2;d3<=2;d3++)
    for (int d4=-2;d4<=2;d4++) {
        double c0=step(cf[0],d0), c1=step(cf[1],d1), c2=step(cf[2],d2), c3=step(cf[3],d3), c4=step(cf[4],d4);
        double z1=0, z2=0;
        for (int i=0;i<512;i++) {
            double x=(i==0)?1.0:0.0;
            double y = c0*x + z1;
            z1 = c1*x - c3*y + z2;
            z2 = c2*x - c4*y;
            out[i] = (float)y;
        }
        int df = count_diffs(out, ref);
        if (df < best) { best = df; bc[0]=c0; bc[1]=c1; bc[2]=c2; bc[3]=c3; bc[4]=c4; }
    }
    printf("\nDOUBLE-state TDF-II (f32 coeffs ±2ulp): best=%d/512 ulps=(%d,%d,%d,%d,%d)\n",
           best, ulpd(bc[0],cf[0]), ulpd(bc[1],cf[1]), ulpd(bc[2],cf[2]), ulpd(bc[3],cf[3]), ulpd(bc[4],cf[4]));

    /* 3. Test vDSP_biquadD (double!) with f32 coeffs AND exact double coeffs! */
    {
        double cd[5] = {G*(1.0+c*wz+wz*wz)/dp, G*2.0*(wz*wz-1.0)/dp, G*(1.0-c*wz+wz*wz)/dp, 2.0*(wp*wp-1.0)/dp, (1.0-c*wp+wp*wp)/dp};
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(cd, 1);
        double in[512]={0}, o[512], dly[4]={0}; in[0]=1.0;
        vDSP_biquadD(st, dly, in, 1, o, 1, 512);
        vDSP_biquad_DestroySetupD(st);
        for (int i=0;i<512;i++) out[i]=(float)o[i];
        printf("vDSP_biquadD (exact double): diffs=%d/512\n", count_diffs(out, ref));
    }

    /* 4. Test 1-sec vDSP_biquadm(4-ch) with ±4 ULP on b0..a2 (maybe wider than ±2?!) */
    /* Wait: earlier we got (1, -1, 1, 0, 0) which is INTERIOR to ±2!
       WHAT ABOUT: TDF2_fma with NEGATED a1, a2 vs fmaf(c1,x,z2) - a1*y vs fmaf(-a1,y,z2) + c1*x?!
       Wait: for i >= 1, x == 0.0f!! So b1*x = 0, b2*x = 0!
       At i = 0: y0 = b0, z1 = b1 - a1*b0, z2 = b2 - a2*b0!
       At i = 1: y1 = z1, z1 = -a1*y1 + z2, z2 = -a2*y1!
       CHECK y[i] FOR i >= 2!! For i >= 2, x == 0, so TDF-II is LITERALLY:
         y[i] = z1; z1 = fmaf(-a1, y[i], z2); z2 = -a2 * y[i];
       Wait: DOES b87 match ref[i] for i = 2..15?! Let's see from the print above! */
    return 0;
}
