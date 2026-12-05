#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static int ulp_diff(float a, float b) {
    uint32_t ua = f2u(a), ub = f2u(b);
    int32_t ia = (ua & 0x80000000u) ? (int32_t)(0x80000000u - ua) : (int32_t)ua;
    int32_t ib = (ub & 0x80000000u) ? (int32_t)(0x80000000u - ub) : (int32_t)ub;
    return ia - ib;
}

static void eval_arch(const float *x, int N, int bs, const float u[25], float *out, int arch) {
    float hf[50] = {0}, he2[25] = {0}, ho2[25] = {0}, he[25] = {0}, ho[25] = {0};
    for (int k = 0; k < 49; k++) hf[k] = u[abs(k - 24)];
    for (int j = 0; j < 25; j++) {
        he[j] = hf[2*j]; he2[j] = 2.0f * hf[2*j];
        ho[j] = hf[2*j+1]; ho2[j] = 2.0f * hf[2*j+1];
    }
    float sf = 1.0f + 1e-6f, inv_sf = 1.0f / sf;
    float xh[32] = {0}, z2h[64] = {0}, zeh[32] = {0}, zoh[32] = {0};

    for (int pos = 0; pos < N; pos += bs) {
        int n = (pos + bs <= N) ? bs : (N - pos);
        float px[1100] = {0}, ze[1024], zo[1024];
        memcpy(px, xh, 24 * 4);
        for (int i = 0; i < n; i++) px[24 + i] = x[pos + i] * sf;
        memcpy(xh, px + n, 24 * 4);

        if (arch == 0 || arch == 1 || arch == 2 || arch == 3 || arch == 4) {
            vDSP_conv(px, 1, he2 + 24, -1, ze, 1, n, 25);
            vDSP_conv(px, 1, ho2 + 24, -1, zo, 1, n, 25);
        } else if (arch == 5) {
            // IF=+1 with pre-reversed
            float he2r[25], ho2r[25] = {0};
            for (int j = 0; j < 25; j++) he2r[j] = he2[24 - j];
            for (int j = 0; j < 24; j++) ho2r[j + 1] = ho2[23 - j];
            vDSP_conv(px, 1, he2r, 1, ze, 1, n, 25);
            vDSP_conv(px, 1, ho2r, 1, zo, 1, n, 25);
        } else if (arch == 6) {
            // ho2_L pad on left + IF=-1 (wait: ho2_L[0]=0, ho2_L[1..24]=ho2[0..23], then p=24 is 0)
            vDSP_conv(px, 1, he2 + 24, -1, ze, 1, n, 25);
            vDSP_conv(px + 1, 1, ho2 + 23, -1, zo, 1, n, 24);
        }

        if (arch == 0 || arch == 2 || arch == 5 || arch == 6) {
            float pz[2200] = {0};
            memcpy(pz, z2h, 48 * 4);
            for (int i = 0; i < n; i++) { pz[48 + 2*i] = ze[i]; pz[48 + 2*i + 1] = zo[i]; }
            memcpy(z2h, pz + 2*n, 48 * 4);
            if (arch == 2) {
                for (int i = 0; i < n; i++) {
                    float s = 0.0f; for (int k = 0; k < 49; k++) s += pz[2*i + k] * hf[k];
                    out[pos + i] = s;
                }
            } else {
                for (int i = 0; i < n; i++) vDSP_dotpr(pz + 2*i, 1, hf, 1, out + pos + i, 49);
            }
        } else if (arch == 1 || arch == 3) {
            float pe[1100] = {0}, po[1100] = {0};
            memcpy(pe, zeh, 24 * 4); memcpy(pe + 24, ze, n * 4); memcpy(zeh, pe + n, 24 * 4);
            memcpy(po, zoh, 24 * 4); memcpy(po + 24, zo, n * 4); memcpy(zoh, po + n, 24 * 4);
            for (int i = 0; i < n; i++) {
                float ye = 0, yo = 0;
                if (arch == 1) {
                    vDSP_dotpr(pe + i, 1, he, 1, &ye, 25);
                    vDSP_dotpr(po + i, 1, ho, 1, &yo, 24);
                } else {
                    for (int k = 0; k < 25; k++) ye += pe[i + k] * he[k];
                    for (int k = 0; k < 24; k++) yo += po[i + k] * ho[k];
                }
                out[pos + i] = ye + yo;
            }
        } else if (arch == 4) {
            // dn: conv(pe, he, 25) + conv(po, ho, 24)
            float pe[1100] = {0}, po[1100] = {0}, ye[1024], yo[1024];
            memcpy(pe, zeh, 24 * 4); memcpy(pe + 24, ze, n * 4); memcpy(zeh, pe + n, 24 * 4);
            memcpy(po, zoh, 24 * 4); memcpy(po + 24, zo, n * 4); memcpy(zoh, po + n, 24 * 4);
            vDSP_conv(pe, 1, he + 24, -1, ye, 1, n, 25);
            vDSP_conv(po, 1, ho + 23, -1, yo, 1, n, 24);
            for (int i = 0; i < n; i++) out[pos + i] = ye[i] + yo[i];
        }
        for (int i = 0; i < n; i++) out[pos + i] *= inv_sf;
    }
}

static double score(const float *x, const float *r1, const float *r4, const float *r16,
                    const float u[25], int arch, int *ex1, int *ex4, int *ex16, int *md4, int *md16) {
    float y1[1024], y4[1024], y16[1024];
    eval_arch(x, 1024, 1, u, y1, arch);
    eval_arch(x, 1024, 4, u, y4, arch);
    eval_arch(x, 1024, 16, u, y16, arch);
    double cost = 0.0;
    int e1=0, e4=0, e16=0, m4=0, m16=0;
    for (int i = 24; i < 1024; i++) {
        int u1 = ulp_diff(y1[i], r1[i]);
        int u4 = ulp_diff(y4[i], r4[i]);
        int u16 = ulp_diff(y16[i], r16[i]);
        if (u1 == 0) e1++;
        if (u4 == 0) e4++;
        if (u16 == 0) e16++;
        int rd4 = ulp_diff(r4[i], r1[i]), yd4 = ulp_diff(y4[i], y1[i]);
        int rd16 = ulp_diff(r16[i], r1[i]), yd16 = ulp_diff(y16[i], y1[i]);
        if (rd4 != 0 && rd4 == yd4) m4++;
        if (rd16 != 0 && rd16 == yd16) m16++;
        double d1 = (double)y1[i] - r1[i];
        double d4 = (double)y4[i] - r4[i];
        double d16 = (double)y16[i] - r16[i];
        cost += d1*d1 + d4*d4 + d16*d16;
    }
    if (ex1) *ex1 = e1; if (ex4) *ex4 = e4; if (ex16) *ex16 = e16;
    if (md4) *md4 = m4; if (md16) *md16 = m16;
    return cost;
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    float x[1024], r1[1024], r4[1024], r16[1024];
    double hdn[49];
    snprintf(path, sizeof(path), "%s/os1_wn_in.f32", dir); FILE *f = fopen(path, "rb"); fread(x, 4, 1024, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_wn_bs1.f32", dir); f = fopen(path, "rb"); fread(r1, 4, 1024, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_wn_bs4.f32", dir); f = fopen(path, "rb"); fread(r4, 4, 1024, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_wn_bs16.f32", dir); f = fopen(path, "rb"); fread(r16, 4, 1024, f); fclose(f);
    snprintf(path, sizeof(path), "%s/os1_hdn_49.f64", dir); f = fopen(path, "rb"); fread(hdn, 8, 49, f); fclose(f);

    float u0[25];
    for (int d = 0; d < 25; d++) u0[d] = (float)(0.5 * (hdn[24 - d] + hdn[24 + d]));
    u0[8] = 0.0f; u0[16] = 0.0f;

    const char *names[] = {
        "0: up=conv(25,25R) dn=dotpr(49)",
        "1: up=conv(25,25R) dn=dotpr(25+24)",
        "2: up=conv(25,25R) dn=scalar(49)",
        "3: up=conv(25,25R) dn=scalar(25+24)",
        "4: up=conv(25,25R) dn=conv(25,24)",
        "5: up=conv+1(25,25L) dn=dotpr(49)",
        "6: up=conv(25,24)  dn=dotpr(49)"
    };
    int steps[] = {32, 16, 8, 4, 2, 1};

    for (int a = 0; a < 7; a++) {
        float u[25]; memcpy(u, u0, sizeof(u));
        int e1, e4, e16, m4, m16;
        double best = score(x, r1, r4, r16, u, a, &e1, &e4, &e16, &m4, &m16);
        for (int pass = 0; pass < 3; pass++) {
            for (int si = 0; si < 6; si++) {
                int st = steps[si];
                for (int d = 0; d < 24; d++) {
                    if (d == 8 || d == 16) continue;
                    uint32_t base = f2u(u[d]);
                    for (int sgn = -1; sgn <= 1; sgn += 2) {
                        u[d] = u2f(base + (uint32_t)(sgn * st));
                        double c = score(x, r1, r4, r16, u, a, NULL, NULL, NULL, NULL, NULL);
                        if (c < best) { best = c; base = f2u(u[d]); }
                        else { u[d] = u2f(base); }
                    }
                }
            }
        }
        best = score(x, r1, r4, r16, u, a, &e1, &e4, &e16, &m4, &m16);
        printf("%-35s | ex: %4d/%4d/%4d | md4=%3d/275 md16=%3d/574 | rms=%.3e\n",
               names[a], e1, e4, e16, m4, m16, sqrt(best / 3000.0));
    }
    return 0;
}
