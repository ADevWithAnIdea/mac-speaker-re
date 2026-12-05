#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float step_ulp(float x, int d) {
    uint32_t u; memcpy(&u, &x, 4);
    if (x >= 0.0f) u = (uint32_t)((int32_t)u + d);
    else u = (uint32_t)((int32_t)u - d);
    float r; memcpy(&r, &u, 4);
    return r;
}

static float ss_bs1(float b0, float b1, float b2, float a1, float a2, float val, float init_g) {
    float z1 = init_g * (1.0f - b0), z2 = init_g * (b2 - a2);
    float y = init_g;
    for (int i = 0; i < 20000; i++) {
        y = fmaf(b0, val, z1);
        z1 = fmaf(-a1, y, fmaf(b1, val, z2));
        z2 = fmaf(b2, val, -a2 * y);
    }
    return y;
}

static double ss_biquadm(const double c[5], float val, int bs) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    for (int i = 0; i < bs; i++) in[i] = val;
    const float *ins[1] = {in};
    float *outs[1] = {out};
    int nblk = 24576 / bs;
    double acc = 0.0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk * 5) / 6) {
            for (int i = 0; i < bs; i++) acc += out[i];
            cnt += bs;
        }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

int main(void) {
    FILE *fp = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/G1b.f64", "rb");
    double G1b[49152];
    fread(G1b, sizeof(double), 49152, fp);
    fclose(fp);
    int step_idx = 8192;
    for (int i = 8180; i < 8210; i++) {
        if (G1b[i] < 1.01364) { step_idx = i; break; }
    }
    printf("G1b step_idx = %d, G_before = %.9f, G_mid = %.9f\n", step_idx, G1b[step_idx-1], G1b[20000]);
    for (int k = -2; k < 10; k++) {
        printf("  k=%2d (i=%d): G=%.10f  diff=%.10e\n", k, step_idx+k, G1b[step_idx+k], G1b[step_idx+k] - G1b[step_idx-1]);
    }
    double dx = 0.251188643150958 - 1.0;
    double b0_est = (G1b[step_idx] - G1b[step_idx-1]) / dx;
    printf("Rough b0_est = %.10e (fc_est = %.3f Hz)\n", b0_est, sqrt(fabs(b0_est)) * 48000.0 / M_PI);

    double s11=0, s12=0, s13=0, s22=0, s23=0, s33=0, r1=0, r2=0, r3=0;
    for (int i = step_idx + 10; i < step_idx + 4000; i++) {
        double y0 = G1b[i], y1 = G1b[i-1], y2 = G1b[i-2];
        double f1 = -y1, f2 = -y2, f3 = 1.0;
        s11 += f1*f1; s12 += f1*f2; s13 += f1*f3;
        s22 += f2*f2; s23 += f2*f3; s33 += f3*f3;
        r1 += f1*y0; r2 += f2*y0; r3 += f3*y0;
    }
    double M[3][4] = {{s11,s12,s13,r1},{s12,s22,s23,r2},{s13,s23,s33,r3}};
    for (int p = 0; p < 3; p++) {
        double pv = M[p][p];
        for (int j = p; j < 4; j++) M[p][j] /= pv;
        for (int i = 0; i < 3; i++) if (i != p) {
            double f = M[i][p];
            for (int j = p; j < 4; j++) M[i][j] -= f * M[p][j];
        }
    }
    double a1_fit = M[0][3], a2_fit = M[1][3], c_fit = M[2][3];
    double b0_fit = c_fit / (4.0 * 0.251188643150958);
    printf("LS fit on G1b: a1=%.10f a2=%.10f 1+a1+a2=%.10e b0_fit=%.10e\n",
           a1_fit, a2_fit, 1.0 + a1_fit + a2_fit, b0_fit);

    float a1_0 = (float)a1_fit;
    float a2_0 = (float)a2_fit;
    printf("\nScanning float32 (a1, a2, b0) lattice...\n");
    int hits = 0;
    for (int da1 = -30; da1 <= 30; da1++) {
        float a1 = step_ulp(a1_0, da1);
        for (int da2 = -50; da2 <= 50; da2++) {
            float a2 = step_ulp(a2_0, da2);
            double sum = 1.0 + (double)a1 + (double)a2;
            if (sum < 5.0e-6 || sum > 9.0e-6) continue;
            float b0_c = (float)(0.25 * sum);
            for (int db0 = -80; db0 <= 80; db0++) {
                float b0 = step_ulp(b0_c, db0);
                float b1 = 2.0f * b0, b2 = b0;
                float y7 = ss_bs1(b0, b1, b2, a1, a2, 0.44668359f, 1.0f);
                if (fabsf(y7 - 0.45196554f) > 0.001f) continue;
                float y5 = ss_bs1(b0, b1, b2, a1, a2, 0.56234133f, 1.0f);
                if (fabsf(y5 - 0.56140446f) > 0.001f) continue;
                float y20 = ss_bs1(b0, b1, b2, a1, a2, 0.10000000f, 1.0f);
                if (fabsf(y20 - 0.10087647f) > 0.0005f) continue;
                float y6 = ss_bs1(b0, b1, b2, a1, a2, 0.50118723f, 1.0f);
                if (fabsf(y6 - 0.50201265f) > 0.001f) continue;
                double cf[5] = {b0, b1, b2, a1, a2};
                double s4_1 = ss_biquadm(cf, 1.0f, 4);
                double s8_1 = ss_biquadm(cf, 1.0f, 8);
                if (fabs(s8_1 - 1.01366052) < 0.002 && fabs(s4_1 - 1.00401329) < 0.002) {
                    hits++;
                    double s1_1  = ss_biquadm(cf, 1.0f, 1);
                    double s4_6  = ss_biquadm(cf, 0.50118723f, 4);
                    double s8_6  = ss_biquadm(cf, 0.50118723f, 8);
                    double s8_10 = ss_biquadm(cf, 0.31622777f, 8);
                    printf("HIT #%d: b0=%.9e (0x%08x) a1=%.9f (0x%08x) a2=%.9f (0x%08x) | 1.0:(%.7f,%.7f,%.7f) -6:(%.7f,%.7f,%.7f) -7:%.7f -10_8:%.7f -20:%.7f\n",
                           hits, b0, *(uint32_t*)&b0, a1, *(uint32_t*)&a1, a2, *(uint32_t*)&a2,
                           s1_1, s4_1, s8_1, y6, s4_6, s8_6, y7, s8_10, y20);
                }
            }
        }
    }
    printf("Total hits: %d\n", hits);
    return 0;
}
