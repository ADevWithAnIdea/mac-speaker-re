#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static int ulp_diff(float a, float b) {
    uint32_t ua = f2u(a), ub = f2u(b);
    int32_t ia = (ua & 0x80000000u) ? (int32_t)(0x80000000u - ua) : (int32_t)ua;
    int32_t ib = (ub & 0x80000000u) ? (int32_t)(0x80000000u - ub) : (int32_t)ub;
    return ia - ib;
}

static const double OS1_HALF[25] = {
     0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
    -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
    -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
    -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387,  1.7212848e-20
};

// Solve 25x25 linear system A x = b (Gaussian elimination with partial pivoting)
static void solve25(double A[25][25], double b[25], double x[25]) {
    double M[25][26];
    for (int i = 0; i < 25; i++) {
        for (int j = 0; j < 25; j++) M[i][j] = A[i][j];
        M[i][25] = b[i];
    }
    for (int i = 0; i < 25; i++) {
        int piv = i;
        for (int r = i + 1; r < 25; r++) if (fabs(M[r][i]) > fabs(M[piv][i])) piv = r;
        for (int c = i; c < 26; c++) { double t = M[i][c]; M[i][c] = M[piv][c]; M[piv][c] = t; }
        double d = M[i][i];
        for (int c = i; c < 26; c++) M[i][c] /= d;
        for (int r = 0; r < 25; r++) {
            if (r == i) continue;
            double f = M[r][i];
            for (int c = i; c < 26; c++) M[r][c] -= f * M[i][c];
        }
    }
    for (int i = 0; i < 25; i++) x[i] = M[i][25];
}

// Compute effective 49-tap kernel g[0..48] = 2 * sum_{k} h[k] * h[2m - k]
static void eval_g(const double u[25], double g[49]) {
    double h[49];
    for (int k = 0; k < 49; k++) h[k] = u[abs(k - 24)];
    for (int m = 0; m < 49; m++) {
        double s = 0.0;
        for (int k = 0; k < 49; k++) {
            int j = 2 * m - k;
            if (j >= 0 && j < 49) s += h[k] * h[j];
        }
        g[m] = 2.0 * s;
    }
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    float x[512], r1[512], r4[512], r16[512];
    snprintf(path, sizeof(path), "%s/os1_broad_in.f32", dir); FILE *f = fopen(path, "rb"); fread(x, 4, 512, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_broad_bs1.f32", dir); f = fopen(path, "rb"); fread(r1, 4, 512, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_broad_bs4.f32", dir); f = fopen(path, "rb"); fread(r4, 4, 512, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_broad_bs16.f32", dir); f = fopen(path, "rb"); fread(r16, 4, 512, f); fclose(f);

    double u[25];
    memcpy(u, OS1_HALF, sizeof(u));
    // First check initial residual of double-precision linear convolution
    for (int it = 0; it < 12; it++) {
        double g[49], Jg[25][49];
        eval_g(u, g);
        for (int p = 0; p < 25; p++) {
            double eps = 1e-8;
            double up[25]; memcpy(up, u, sizeof(u)); up[p] += eps;
            double gp[49]; eval_g(up, gp);
            for (int m = 0; m < 49; m++) Jg[p][m] = (gp[m] - g[m]) / eps;
        }
        double A[25][25] = {{0}}, b[25] = {0};
        double sse = 0.0, maxe = 0.0;
        for (int i = 24; i < 512; i++) {
            double pred = 0.0;
            double row[25] = {0};
            for (int m = 0; m < 49; m++) {
                int idx = i - m;
                double xv = (idx >= 0) ? (double)x[idx] : 0.0;
                pred += g[m] * xv;
                for (int p = 0; p < 25; p++) row[p] += Jg[p][m] * xv;
            }
            double res = (double)r1[i] - pred;
            sse += res * res;
            if (fabs(res) > maxe) maxe = fabs(res);
            for (int p = 0; p < 25; p++) {
                b[p] += row[p] * res;
                for (int q = 0; q < 25; q++) A[p][q] += row[p] * row[q];
            }
        }
        for (int p = 0; p < 25; p++) A[p][p] += 1e-14;
        double du[25];
        solve25(A, b, du);
        for (int p = 0; p < 25; p++) u[p] += du[p];
        u[24] = 1.7212848e-20;
        if (it == 0 || it == 11)
            printf("iter %2d: rms=%.3e max=%.3e\n", it, sqrt(sse / 488.0), maxe);
    }

    printf("\nRefined u[0..24] (and float32 hex):\n");
    for (int p = 0; p < 25; p++) {
        float fv = (float)u[p];
        printf("  u[%2d] = %+.12f  f32=0x%08x  (diff_old=%+.3e)\n", p, u[p], f2u(fv), u[p] - OS1_HALF[p]);
    }

    // Now test arch 0 (up=conv(25,25R) dn=dotpr(49)) AND arch 1 (dn=dotpr(25+24)) AND arch 2 (dn=scalar)
    // AND arch 6 (up=conv(25,25R) dn=conv(25,24)) with these refined float32 taps!
    float hf[50] = {0}, he2[25] = {0}, ho2[25] = {0}, he[25] = {0}, ho[25] = {0};
    for (int k = 0; k < 49; k++) hf[k] = (float)u[abs(k - 24)];
    for (int j = 0; j < 25; j++) {
        he[j] = hf[2*j]; he2[j] = 2.0f * hf[2*j];
        ho[j] = hf[2*j+1]; ho2[j] = 2.0f * hf[2*j+1];
    }
    float sf = 1.0f + 1e-6f, inv_sf = 1.0f / sf;
    const char *names[] = {"up=conv(25,25R) dn=dotpr(49)", "up=conv(25,25R) dn=dotpr(25+24)", "up=conv(25,25R) dn=scalar(49)"};
    for (int a = 0; a < 3; a++) {
        float y1[512], y4[512], y16[512];
        int bss[3] = {1, 4, 16};
        float *ys[3] = {y1, y4, y16};
        for (int bi = 0; bi < 3; bi++) {
            int bs = bss[bi];
            float *out = ys[bi];
            float xh[32] = {0}, z2h[64] = {0}, zeh[32] = {0}, zoh[32] = {0};
            for (int pos = 0; pos < 512; pos += bs) {
                int n = (pos + bs <= 512) ? bs : (512 - pos);
                float px[600] = {0}, ze[512], zo[512];
                memcpy(px, xh, 24 * 4);
                for (int i = 0; i < n; i++) px[24 + i] = x[pos + i] * sf;
                memcpy(xh, px + n, 24 * 4);
                vDSP_conv(px, 1, he2 + 24, -1, ze, 1, n, 25);
                vDSP_conv(px, 1, ho2 + 24, -1, zo, 1, n, 25);
                if (a == 0 || a == 2) {
                    float pz[1200] = {0};
                    memcpy(pz, z2h, 48 * 4);
                    for (int i = 0; i < n; i++) { pz[48 + 2*i] = ze[i]; pz[48 + 2*i + 1] = zo[i]; }
                    memcpy(z2h, pz + 2*n, 48 * 4);
                    if (a == 0) {
                        for (int i = 0; i < n; i++) vDSP_dotpr(pz + 2*i, 1, hf, 1, out + pos + i, 49);
                    } else {
                        for (int i = 0; i < n; i++) {
                            float s = 0.0f; for (int k = 0; k < 49; k++) s += pz[2*i + k] * hf[k];
                            out[pos + i] = s;
                        }
                    }
                } else {
                    float pe[600] = {0}, po[600] = {0};
                    memcpy(pe, zeh, 24 * 4); memcpy(pe + 24, ze, n * 4); memcpy(zeh, pe + n, 24 * 4);
                    memcpy(po, zoh, 24 * 4); memcpy(po + 24, zo, n * 4); memcpy(zoh, po + n, 24 * 4);
                    for (int i = 0; i < n; i++) {
                        float ye, yo;
                        vDSP_dotpr(pe + i, 1, he, 1, &ye, 25);
                        vDSP_dotpr(po + i, 1, ho, 1, &yo, 24);
                        out[pos + i] = ye + yo;
                    }
                }
                for (int i = 0; i < n; i++) out[pos + i] *= inv_sf;
            }
        }
        int ex1=0, ex4=0, ex16=0, md4=0, md16=0;
        double e1=0, e16=0;
        for (int i = 24; i < 512; i++) {
            if (f2u(y1[i]) == f2u(r1[i])) ex1++;
            if (f2u(y4[i]) == f2u(r4[i])) ex4++;
            if (f2u(y16[i]) == f2u(r16[i])) ex16++;
            int rd4 = ulp_diff(r4[i], r1[i]), yd4 = ulp_diff(y4[i], y1[i]);
            int rd16 = ulp_diff(r16[i], r1[i]), yd16 = ulp_diff(y16[i], y1[i]);
            if (rd4 != 0 && rd4 == yd4) md4++;
            if (rd16 != 0 && rd16 == yd16) md16++;
            e1 += (double)(y1[i]-r1[i])*(y1[i]-r1[i]);
            e16 += (double)(y16[i]-r16[i])*(y16[i]-r16[i]);
        }
        printf("%-32s | exact: bs1=%3d bs4=%3d bs16=%3d /488 | md4=%3d/117 md16=%3d/234 | rms1=%.2e rms16=%.2e\n",
               names[a], ex1, ex4, ex16, md4, md16, sqrt(e1/488), sqrt(e16/488));
    }
    return 0;
}
