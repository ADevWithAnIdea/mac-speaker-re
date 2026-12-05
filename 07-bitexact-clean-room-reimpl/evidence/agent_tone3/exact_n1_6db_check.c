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
static float step(float x, int d) {
    while (d > 0) { x = nextafterf(x, 1e30f); d--; }
    while (d < 0) { x = nextafterf(x, -1e30f); d++; }
    return x;
}
static void run4(const double *secs, int nsec, float out2[512]) {
    double c4[16 * 20];
    for (int s = 0; s < nsec; s++)
        for (int ch = 0; ch < 4; ch++) {
            int base = s*20 + ch*5;
            if (ch == 2) for (int j=0;j<5;j++) c4[base+j] = secs[s*5+j];
            else { c4[base]=1.0; for (int j=1;j<5;j++) c4[base+j]=0.0; }
        }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)nsec, 4);
    float in0[512]={0}, in2[512]={0}, out0[512]; in2[0]=1.0f;
    const float *ins[4]={in0,in0,in2,in0}; float *outs[4]={out0,out0,out2,out0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
}

int main(void) {
    float ref[512], out[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/shelf_N1_6dB.f32", "rb");
    fread(ref, 4, 512, f); fclose(f);

    const double PId = 3.14159265358979323846;
    double wc = tan(PId * 2000.0 / 48000.0);
    double G = pow(10.0, 6.0 / 20.0), A = sqrt(G);
    double wp = wc * A, wz = wc / A;
    double dA = 1.0 + wp, dB = 1.0 + wc;

    /* For fwd(A,A), exhaustive search where b0_0*b0_1 == ref[0] and b0_0*p2+b1_0 matches ref[250] within 20%! */
    float b00 = (float)(A*(1+wc)/dA), b10 = (float)(A*(wc-1)/dA), a10 = (float)((wp-1)/dA);
    float b01 = (float)(A*(1+wz)/dB), b11 = (float)(A*(wz-1)/dB), a11 = (float)((wc-1)/dB);

    printf("Testing ALL 7^4 * constrained combos around fwd(A,A) and rev(A,A) for N1_6dB:\n");
    for (int rev = 0; rev < 2; rev++) {
        int best = 999; int bestu[6]={0};
        for (int e0 = -3; e0 <= 3; e0++)
        for (int e1 = -3; e1 <= 3; e1++)
        for (int e2 = -2; e2 <= 2; e2++)
        for (int e5 = -2; e5 <= 2; e5++) {
            float c0 = step(b00, e0), c1 = step(b10, e1), c2 = step(a10, e2), c5 = step(a11, e5);
            /* Quick filter: b0_0 * (-a11) + b1_0 must have same sign as ref[250] (<0) and reasonable mag! */
            double res_z = (double)c0 * (-(double)c5) + (double)c1;
            if (fabs(res_z) > 2e-7) continue;
            /* Determine e3 so c0*c3 == ref[0] (±1 ulp)! */
            float c3_t = ref[0] / c0;
            for (int e3 = -1; e3 <= 1; e3++) {
                float c3 = step(c3_t, e3);
                if (ulpd(c0 * c3, ref[0]) != 0) continue;
                /* Determine c4 from ref[1] = c0*(c4 - c5*c3) + c3*(c1 - c2*c0) */
                double c4_est = ((double)ref[1] - (double)c3*((double)c1 - (double)c2*(double)c0))/(double)c0 + (double)c5*(double)c3;
                float c4_t = (float)c4_est;
                for (int e4 = -1; e4 <= 1; e4++) {
                    float c4 = step(c4_t, e4);
                    double s2[10];
                    if (!rev) {
                        s2[0]=c0; s2[1]=c1; s2[2]=0; s2[3]=c2; s2[4]=0;
                        s2[5]=c3; s2[6]=c4; s2[7]=0; s2[8]=c5; s2[9]=0;
                    } else {
                        s2[0]=c3; s2[1]=c4; s2[2]=0; s2[3]=c5; s2[4]=0;
                        s2[5]=c0; s2[6]=c1; s2[7]=0; s2[8]=c2; s2[9]=0;
                    }
                    run4(s2, 2, out);
                    int d = 0; for (int i=0;i<512;i++) if (ulpd(out[i], ref[i])) d++;
                    if (d < best) {
                        best = d;
                        bestu[0]=e0; bestu[1]=e1; bestu[2]=e2;
                        bestu[3]=ulpd(c3,b01); bestu[4]=ulpd(c4,b11); bestu[5]=e5;
                    }
                }
            }
        }
        printf("  rev=%d: best=%3d/512  ulps=(%+d,%+d,%+d | %+d,%+d,%+d)\n",
               rev, best, bestu[0],bestu[1],bestu[2],bestu[3],bestu[4],bestu[5]);
    }
    return 0;
}
