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
    -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387,  1.72e-20
};

static void run_arch(const float *x, int N, int bs, float *out, int arch) {
    float hf[50] = {0}, he2[25] = {0}, ho2[25] = {0}, he[25] = {0}, ho[25] = {0};
    for (int k = 0; k < 49; k++) hf[k] = (float)OS1_HALF[abs(k - 24)];
    for (int j = 0; j < 25; j++) {
        he[j] = hf[2*j]; he2[j] = 2.0f * hf[2*j];
        ho[j] = hf[2*j+1]; ho2[j] = 2.0f * hf[2*j+1]; // ho[24] = 0
    }
    float sf = 1.0f + 1e-6f, inv_sf = 1.0f / sf;

    float xh[32] = {0}, z2h[64] = {0}, zeh[32] = {0}, zoh[32] = {0};
    for (int pos = 0; pos < N; pos += bs) {
        int n = (pos + bs <= N) ? bs : (N - pos);
        float px[600] = {0}, ze[512], zo[512];
        memcpy(px, xh, 24 * 4);
        for (int i = 0; i < n; i++) px[24 + i] = x[pos + i] * sf;
        memcpy(xh, px + n, 24 * 4);

        if (arch == 0 || arch == 1 || arch == 2 || arch == 3) {
            // up: conv(he2, 25) + conv(ho2_padR, 25) [IF=-1]
            vDSP_conv(px, 1, he2 + 24, -1, ze, 1, n, 25);
            vDSP_conv(px, 1, ho2 + 24, -1, zo, 1, n, 25);
        } else if (arch == 4) {
            // up: conv(he2, 25) + conv(ho2, 24)
            vDSP_conv(px, 1, he2 + 24, -1, ze, 1, n, 25);
            vDSP_conv(px + 1, 1, ho2 + 23, -1, zo, 1, n, 24);
        } else if (arch == 5) {
            // up: dotpr(25) + dotpr(24) (block-size invariant)
            for (int i = 0; i < n; i++) {
                vDSP_dotpr(px + i, 1, he2, 1, ze + i, 25);
                vDSP_dotpr(px + 1 + i, 1, ho2, 1, zo + i, 24);
            }
        }

        if (arch == 0) {
            // dn: vDSP_dotpr(49)
            float pz[1200] = {0};
            memcpy(pz, z2h, 48 * 4);
            for (int i = 0; i < n; i++) { pz[48 + 2*i] = ze[i]; pz[48 + 2*i + 1] = zo[i]; }
            memcpy(z2h, pz + 2*n, 48 * 4);
            for (int i = 0; i < n; i++) vDSP_dotpr(pz + 2*i, 1, hf, 1, out + pos + i, 49);
        } else if (arch == 1) {
            // dn: polyphase dotpr(25) + dotpr(24)
            float pe[600] = {0}, po[600] = {0};
            memcpy(pe, zeh, 24 * 4); memcpy(pe + 24, ze, n * 4); memcpy(zeh, pe + n, 24 * 4);
            memcpy(po, zoh, 24 * 4); memcpy(po + 24, zo, n * 4); memcpy(zoh, po + n, 24 * 4);
            for (int i = 0; i < n; i++) {
                float ye, yo;
                vDSP_dotpr(pe + i, 1, he, 1, &ye, 25);
                vDSP_dotpr(po + 1 + i, 1, ho, 1, &yo, 24);
                out[pos + i] = ye + yo;
            }
        } else if (arch == 2) {
            // dn: scalar FMA 49-tap
            float pz[1200] = {0};
            memcpy(pz, z2h, 48 * 4);
            for (int i = 0; i < n; i++) { pz[48 + 2*i] = ze[i]; pz[48 + 2*i + 1] = zo[i]; }
            memcpy(z2h, pz + 2*n, 48 * 4);
            for (int i = 0; i < n; i++) {
                float s = 0.0f;
                for (int k = 0; k < 49; k++) s += pz[2*i + k] * hf[k];
                out[pos + i] = s;
            }
        } else if (arch == 3 || arch == 4 || arch == 5) {
            // dn: polyphase vDSP_conv(25) + vDSP_conv(25_padR)
            float pe[600] = {0}, po[600] = {0}, ye[512], yo[512];
            memcpy(pe, zeh, 24 * 4); memcpy(pe + 24, ze, n * 4); memcpy(zeh, pe + n, 24 * 4);
            memcpy(po, zoh, 24 * 4); memcpy(po + 24, zo, n * 4); memcpy(zoh, po + n, 24 * 4);
            vDSP_conv(pe, 1, he + 24, -1, ye, 1, n, 25);
            vDSP_conv(po, 1, ho + 24, -1, yo, 1, n, 25);
            for (int i = 0; i < n; i++) out[pos + i] = ye[i] + yo[i];
        }
        for (int i = 0; i < n; i++) out[pos + i] *= inv_sf;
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

    const char *names[] = {
        "0: up=conv(25,25R) dn=dotpr(49)",
        "1: up=conv(25,25R) dn=dotpr(25+24)",
        "2: up=conv(25,25R) dn=scalar(49)",
        "3: up=conv(25,25R) dn=conv(25,25R)",
        "4: up=conv(25,24)  dn=conv(25,25R)",
        "5: up=dotpr(25+24) dn=conv(25,25R)"
    };
    for (int a = 0; a < 6; a++) {
        float y1[512], y4[512], y16[512];
        run_arch(x, 512, 1, y1, a);
        run_arch(x, 512, 4, y4, a);
        run_arch(x, 512, 16, y16, a);
        int match_d4 = 0, tot_r4 = 0, tot_y4 = 0;
        int match_d16 = 0, tot_r16 = 0, tot_y16 = 0;
        double err1 = 0, err16 = 0;
        for (int i = 24; i < 512; i++) {
            int rd4 = ulp_diff(r4[i], r1[i]), yd4 = ulp_diff(y4[i], y1[i]);
            int rd16 = ulp_diff(r16[i], r1[i]), yd16 = ulp_diff(y16[i], y1[i]);
            if (rd4 != 0) tot_r4++;
            if (yd4 != 0) tot_y4++;
            if (rd4 != 0 && rd4 == yd4) match_d4++;
            if (rd16 != 0) tot_r16++;
            if (yd16 != 0) tot_y16++;
            if (rd16 != 0 && rd16 == yd16) match_d16++;
            err1 += (double)(y1[i] - r1[i]) * (y1[i] - r1[i]);
            err16 += (double)(y16[i] - r16[i]) * (y16[i] - r16[i]);
        }
        printf("%-35s | d4: %3d/%3d (y=%3d) | d16: %3d/%3d (y=%3d) | rms1=%.2e rms16=%.2e\n",
               names[a], match_d4, tot_r4, tot_y4, match_d16, tot_r16, tot_y16,
               sqrt(err1/488), sqrt(err16/488));
    }
    return 0;
}
