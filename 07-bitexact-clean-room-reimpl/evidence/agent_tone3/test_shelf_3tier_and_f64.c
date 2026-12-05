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

/* Test Apple's 3-tier vectorized TDF-II AND TDF-II with every FMA variant AND vDSP_biquadD (double!) */
static void run_3tier(const float c[5], float out[512]) {
    double b0=c[0], b1=c[1], b2=c[2], a1=c[3], a2=c[4];
    double Hd[8], C1d[8], C2d[8];
    double s1=0, s2=0;
    for (int k=0;k<8;k++) {
        double x = (k==0)?1.0:0.0;
        double y = b0*x + s1;
        s1 = b1*x - a1*y + s2;
        s2 = b2*x - a2*y;
        Hd[k] = y;
    }
    s1=1; s2=0;
    for (int k=0;k<8;k++) {
        double y = s1; s1 = -a1*y + s2; s2 = -a2*y; C1d[k] = y;
    }
    s1=0; s2=1;
    for (int k=0;k<8;k++) {
        double y = s1; s1 = -a1*y + s2; s2 = -a2*y; C2d[k] = y;
    }
    float H[8], C1[8], C2[8];
    for (int k=0;k<8;k++) { H[k]=(float)Hd[k]; C1[k]=(float)C1d[k]; C2[k]=(float)C2d[k]; }
    float z1=0, z2=0;
    float in[512]={0}; in[0]=1.0f;
    for (int i=0;i<512;i+=8) {
        const float *x = in + i;
        float *y = out + i;
        for (int k=0;k<4;k++) {
            float acc = H[k] * x[0];
            for (int j=1;j<=k;j++) acc = fmaf(H[k-j], x[j], acc);
            acc = fmaf(C1[k], z1, acc);
            acc = fmaf(C2[k], z2, acc);
            y[k] = acc;
        }
        for (int k=4;k<8;k++) {
            float A = fmaf(C1[k], z1, fmaf(H[k-3], x[3], fmaf(H[k-2], x[2], fmaf(H[k-1], x[1], H[k]*x[0]))));
            float B = fmaf(C2[k], z2, H[k-4] * x[4]);
            for (int j=5;j<=k;j++) B = fmaf(H[k-j], x[j], B);
            y[k] = A + B;
        }
        z1 = fmaf(-c[3], y[7], fmaf(-c[4], y[6], fmaf(c[1], x[7], c[2]*x[6])));
        z2 = fmaf(-c[4], y[7], c[2]*x[7]);
    }
}

/* Test TDF-II with z1 = (b1*x + z2) - a1*y vs (b1*x - a1*y) + z2 vs fma variants */
static void run_tdf2_var(int v, const float c[5], float out[512]) {
    float z1=0, z2=0;
    for (int i=0;i<512;i++) {
        float x = (i==0)?1.0f:0.0f;
        float y = fmaf(c[0], x, z1);
        if (v == 0) {
            z1 = fmaf(c[1], x, fmaf(-c[3], y, z2));
            z2 = fmaf(c[2], x, -c[4]*y);
        } else if (v == 1) {
            z1 = fmaf(-c[3], y, c[1]*x) + z2;
            z2 = fmaf(-c[4], y, c[2]*x);
        } else if (v == 2) {
            z1 = fmaf(c[1], x, z2) - c[3]*y;
            z2 = c[2]*x - c[4]*y;
        } else {
            /* DF-II with FMA */
            float w = fmaf(-c[4], z2, fmaf(-c[3], z1, x));
            y = fmaf(c[2], z2, fmaf(c[1], z1, c[0]*w));
            z2 = z1; z1 = w;
        }
        out[i] = y;
    }
}

/* Test 2-sec split@wc with ±3 ULP on N1_orig (Slot 7) using BOTH orders! */
static int test_4ch(const double *secs, int nsec, const float *ref) {
    double c4[16 * 20];
    for (int s = 0; s < nsec; s++)
        for (int ch = 0; ch < 4; ch++) {
            int base = s*20 + ch*5;
            if (ch == 2) for (int j=0;j<5;j++) c4[base+j] = secs[s*5+j];
            else { c4[base]=1.0; for (int j=1;j<5;j++) c4[base+j]=0.0; }
        }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)nsec, 4);
    float in0[512]={0}, in2[512]={0}, out0[512], out2[512]; in2[0]=1.0f;
    const float *ins[4]={in0,in0,in2,in0}; float *outs[4]={out0,out0,out2,out0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
    return count_diffs(out2, ref);
}

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char path[256];
    float ref[512], out[512];
    const double PId = 3.14159265358979323846;

    /* Check N2_6dB @ 32k */
    snprintf(path, sizeof(path), "%s/shelf32k_N2_6dB.f32", S);
    FILE *f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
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
    for (int m = 0; m < 5; m++) {
        int best = 999;
        for (int d0=-2;d0<=2;d0++)
        for (int d1=-2;d1<=2;d1++)
        for (int d2=-2;d2<=2;d2++)
        for (int d3=-2;d3<=2;d3++)
        for (int d4=-2;d4<=2;d4++) {
            float tc[5] = {step(cf[0],d0), step(cf[1],d1), step(cf[2],d2), step(cf[3],d3), step(cf[4],d4)};
            if (m == 0) run_3tier(tc, out);
            else run_tdf2_var(m-1, tc, out);
            int df = count_diffs(out, ref);
            if (df < best) best = df;
        }
        printf("N2_6dB m=%d: best=%d/512\n", m, best);
    }

    /* Check N2_6dB with double-precision TDF-II (exact double coeffs AND float-casted coeffs)! */
    double cd[5] = {G*(1.0+c*wz+wz*wz)/dp, G*2.0*(wz*wz-1.0)/dp, G*(1.0-c*wz+wz*wz)/dp, 2.0*(wp*wp-1.0)/dp, (1.0-c*wp+wp*wp)/dp};
    {
        double z1=0,z2=0;
        for (int i=0;i<512;i++) {
            double x=(i==0)?1.0:0.0;
            double y = cd[0]*x + z1;
            z1 = cd[1]*x - cd[3]*y + z2;
            z2 = cd[2]*x - cd[4]*y;
            out[i] = (float)y;
        }
        printf("N2_6dB double TDF-II (exact double coeffs): diffs=%d/512\n", count_diffs(out, ref));
    }
    /* ALSO check N1_orig (Slot 7) with double TDF-II AND 2-sec split_n1 search! */
    snprintf(path, sizeof(path), "%s/shelf32k_N1_orig.f32", S);
    f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
    double f0 = 1539.9212646484375, f1 = 1026.6142578125, g = 1.3668289184570312;
    wc = tan(PId * sqrt(f0 * f1) / 48000.0);
    G = pow(10.0, g / 20.0); double A = sqrt(G);
    {
        double dp1 = 1.0 + wc*A;
        double c1[5] = {G*(1.0+wc/A)/dp1, G*(wc/A-1.0)/dp1, 0, (wc*A-1.0)/dp1, 0};
        double z1=0;
        for (int i=0;i<512;i++) {
            double x=(i==0)?1.0:0.0;
            double y = c1[0]*x + z1;
            z1 = c1[1]*x - c1[3]*y;
            out[i] = (float)y;
        }
        printf("N1_orig double TDF-II (exact double coeffs): diffs=%d/512\n", count_diffs(out, ref));
    }
    /* Check 2-sec split_n1 on N1_orig with ±2 ULP search on all 6 coeffs! */
    {
        double d0 = 1.0/A + wc, d1 = 1.0 + wc;
        float s[6] = {
            (float)((1.0+wc)/d0), (float)((wc-1.0)/d0), (float)((wc-1.0/A)/d0),
            (float)((A+wc)/d1),   (float)((wc-A)/d1),   (float)((wc-1.0)/d1)
        };
        int best = 999;
        int bd[6]={0};
        for (int e0=-1;e0<=1;e0++)
        for (int e1=-1;e1<=1;e1++)
        for (int e2=-1;e2<=1;e2++)
        for (int e3=-1;e3<=1;e3++)
        for (int e4=-1;e4<=1;e4++)
        for (int e5=-1;e5<=1;e5++) {
            double s2[10] = {
                step(s[0],e0), step(s[1],e1), 0, step(s[2],e2), 0,
                step(s[3],e3), step(s[4],e4), 0, step(s[5],e5), 0
            };
            int df = test_4ch(s2, 2, ref);
            if (df < best) { best = df; bd[0]=e0;bd[1]=e1;bd[2]=e2;bd[3]=e3;bd[4]=e4;bd[5]=e5; }
        }
        printf("N1_orig 2-sec split_n1 ±1ulp: best=%d/512 ulps=(%d,%d,%d | %d,%d,%d)\n",
               best, bd[0],bd[1],bd[2],bd[3],bd[4],bd[5]);
    }
    return 0;
}
