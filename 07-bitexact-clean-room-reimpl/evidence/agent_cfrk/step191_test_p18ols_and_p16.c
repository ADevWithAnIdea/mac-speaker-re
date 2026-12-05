#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

typedef struct { float x[12]; float out_ref; } Sample;

static float w_hs[24], T_eff;
static void init_lim(void) {
    union { uint32_t u; float f; } u_tm = { 0x3f7fffd9u };
    T_eff = (float)(pow(10.0, -3.0 / 20.0) * (double)u_tm.f);
    double sw = 0.0;
    for (int k = 0; k < 24; k++) sw += sin(M_PI * (double)(k + 1) / 25.0);
    float inv_sw = (float)(1.0 / sw);
    for (int k = 0; k < 24; k++) w_hs[k] = (float)sin(M_PI * (double)(k + 1) / 25.0) * inv_sw;
}
static float eval_out_from_pk(float pk) {
    float gi = (pk > T_eff) ? (T_eff / pk) : 1.0f;
    float g_buf[48], g_sm[24];
    for (int i = 0; i < 48; i++) g_buf[i] = gi;
    vDSP_conv(g_buf, 1, w_hs + 23, -1, g_sm, 1, 16, 24);
    return 0.5f * g_sm[0];
}

static void solve_ols(const Sample *s, int N, double h_out[12]) {
    double A[12][13] = {{0}};
    for (int t = 0; t < N; t++) {
        double g = (double)s[t].out_ref / 0.5;
        double pk = (double)T_eff / g;
        /* Determine sign using x[5] */
        double sgn = (s[t].x[5] >= 0) ? 1.0 : -1.0;
        double y = pk * sgn;
        for (int i = 0; i < 12; i++) {
            A[i][12] += (double)s[t].x[i] * y;
            for (int j = 0; j < 12; j++) A[i][j] += (double)s[t].x[i] * (double)s[t].x[j];
        }
    }
    for (int i = 0; i < 12; i++) {
        int piv = i;
        for (int r = i + 1; r < 12; r++) if (fabs(A[r][i]) > fabs(A[piv][i])) piv = r;
        for (int c = 0; c <= 12; c++) { double tmp = A[i][c]; A[i][c] = A[piv][c]; A[piv][c] = tmp; }
        for (int r = i + 1; r < 12; r++) {
            double f = A[r][i] / A[i][i];
            for (int c = i; c <= 12; c++) A[r][c] -= f * A[i][c];
        }
    }
    for (int i = 11; i >= 0; i--) {
        double sum = A[i][12];
        for (int c = i + 1; c < 12; c++) sum -= A[i][c] * h_out[c];
        h_out[i] = sum / A[i][i];
    }
}

static int score_batch(const Sample *s, int N, const float h[12], int P, int lz, int *max_u, int *sum_u) {
    float Hp[32] = {0};
    for (int m = 0; m < 12; m++) Hp[lz + m] = h[m];
    int nd = 0, mu = 0, su = 0;
    for (int i = 0; i < N; i++) {
        float pad[560] = {0}, out[512];
        for (int m = 0; m < 12; m++) pad[(P - 1) + 205 - (lz + m)] = s[i].x[m];
        vDSP_conv(pad, 1, Hp + P - 1, -1, out, 1, 512, (vDSP_Length)P);
        float o = eval_out_from_pk(fabsf(out[205]));
        int u = abs((int)f2u(o) - (int)f2u(s[i].out_ref));
        if (u) { nd++; su += u; if (u > mu) mu = u; }
    }
    *max_u = mu; *sum_u = su;
    return nd;
}

static void run_phase(const char *name, const char *path) {
    FILE *f = fopen(path, "rb");
    Sample s[200]; int N = (int)fread(s, sizeof(Sample), 200, f); fclose(f);
    double hd[12];
    solve_ols(s, N, hd);
    printf("\n=== %s (N=%d) OLS ===\n", name, N);
    double sm = 0;
    for (int m = 0; m < 12; m++) { sm += hd[m]; printf("  h[%2d] = %+.10f (0x%08x)\n", m, hd[m], f2u((float)hd[m])); }
    printf("  Sum = %.10f\n", sm);

    int cfgs[5][2] = {{12,0}, {16,0}, {16,2}, {16,4}, {15,0}};
    for (int ci = 0; ci < 5; ci++) {
        int P = cfgs[ci][0], lz = cfgs[ci][1];
        float h[12]; for (int m=0;m<12;m++) h[m] = (float)hd[m];
        int mu=0, su=0;
        int nd0 = score_batch(s, N, h, P, lz, &mu, &su);
        /* Coordinate descent +-5 ULP */
        int improved = 1;
        while (improved) {
            improved = 0;
            for (int m = 0; m < 12; m++) {
                uint32_t u0 = f2u(h[m]);
                int best_su = su, best_nd = nd0, best_mu = mu;
                uint32_t best_u = u0;
                for (int du = -4; du <= 4; du++) {
                    if (du == 0) continue;
                    h[m] = u2f(u0 + (uint32_t)du);
                    int m2=0, s2=0, n2 = score_batch(s, N, h, P, lz, &m2, &s2);
                    if (s2 < best_su || (s2 == best_su && n2 < best_nd)) {
                        best_su = s2; best_nd = n2; best_mu = m2; best_u = u0 + (uint32_t)du;
                    }
                }
                h[m] = u2f(best_u);
                if (best_u != u0) { su = best_su; nd0 = best_nd; mu = best_mu; improved = 1; }
            }
        }
        printf("  P=%2d lz=%d -> nd=%3d/%d sum_u=%3d max_u=%d\n", P, lz, nd0, N, su, mu);
        if (ci == 0 || ci == 3) {
            printf("    refined: ");
            for (int m=0;m<12;m++) printf("0x%08x ", f2u(h[m]));
            printf("\n");
        }
    }
}

int main(void) {
    init_lim();
    run_phase("P18", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin");
    run_phase("P38", "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p38.bin");
    return 0;
}
