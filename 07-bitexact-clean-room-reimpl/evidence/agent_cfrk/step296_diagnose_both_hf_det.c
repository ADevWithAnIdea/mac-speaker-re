#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char path[512];
    const size_t N = 613134;
    float *in2 = malloc(N * 2 * 4);
    float *ref = malloc(N * 2 * 4);
    snprintf(path, sizeof(path), "%s/hf_in_syssounds.f32", dir);
    FILE *f = fopen(path, "rb"); fread(in2, 4, N * 2, f); fclose(f);
    snprintf(path, sizeof(path), "%s/ref_hf_sat0_de0.f32", dir);
    f = fopen(path, "rb"); fread(ref, 4, N * 2, f); fclose(f);

    double det_c[30];
    const int orders[3] = { 4, 4, 2 };
    const int sidxs[3]  = { 0, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };
    const int ishps[3]  = { 1, 1, 0 };
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int ch = 0; ch < 2; ch++) {
            det_c[s*10 + ch*5 + 0] = (double)b0; det_c[s*10 + ch*5 + 1] = (double)b1;
            det_c[s*10 + ch*5 + 2] = (double)b0; det_c[s*10 + ch*5 + 3] = (double)a1;
            det_c[s*10 + ch*5 + 4] = (double)a2;
        }
    }
    vDSP_biquadm_Setup det_setup = vDSP_biquadm_CreateSetup(det_c, 3, 2);

    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    const int nblk = (int)((N + 511) / 512);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    float D = 0.0f;

    // 1. Inspect blk 1130..1142 and blk 1155..1168 and blk 1058..1068
    float *D_arr = malloc(nblk * 4);
    float *d_arr = malloc(nblk * 4);
    float *rf_arr = malloc(nblk * 4);
    float *rb_arr = malloc(nblk * 4);
    float *pk_arr = malloc(nblk * 4);
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        float pk = 0.0f;
        for (size_t i = 0; i < n; i++) {
            bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1];
            if (fabsf(bufL[i]) > pk) pk = fabsf(bufL[i]);
            if (fabsf(bufR[i]) > pk) pk = fabsf(bufR[i]);
        }
        const float *ins[2] = { bufL, bufR };
        float *outs[2] = { tmpL, tmpR };
        vDSP_biquadm(det_setup, ins, 1, outs, 1, n);
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(bufL, 1, &eL, n); vDSP_svesq(bufR, 1, &eR, n);
        vDSP_svesq(tmpL, 1, &bL, n); vDSP_svesq(tmpR, 1, &bR, n);
        float rf = sqrtf((eL + eR) / (float)(2 * n));
        float rb = sqrtf((bL + bR) / (float)(2 * n));
        float d = 20.0f * log10f(rb / (rf + 1e-6f) + 1e-6f);
        float r = expf(-(float)n / (0.1f * 48000.0f));
        D = fmaf(1.0f - r, d - D, D);
        D_arr[b] = D; d_arr[b] = d; rf_arr[b] = rf; rb_arr[b] = rb; pk_arr[b] = pk;
    }

    int ranges[][2] = {{295, 305}, {948, 957}, {1055, 1068}, {1130, 1142}, {1155, 1168}};
    for (int ri = 0; ri < 5; ri++) {
        printf("=== Range %d..%d ===\n", ranges[ri][0], ranges[ri][1]);
        for (int b = ranges[ri][0]; b <= ranges[ri][1]; b++) {
            printf("  blk %4d: rf=%.3e rb=%.3e d=%9.4f D=%10.5f pk=%.3e\n",
                   b, rf_arr[b], rb_arr[b], d_arr[b], D_arr[b], pk_arr[b]);
        }
    }

    // 2. Test EVERY dB -> linear formula on ALL 17 clean sf-only blocks!
    int clean_blks[] = {188, 201, 202, 205, 244, 245, 249, 253, 260, 683, 687, 831, 842, 1092, 1132, 1134, 1150};
    int n_clean = 17;
    // Also check exact sf for ALL blocks where -40 < D < -30 and b not in the 5 D-miss runs!
    printf("\n=== Testing dB->lin formulas on ALL 17 clean sf-only blocks (+ all clean active blocks) ===\n");
    const char *fnames[] = {
        "0: (float)(pow(10, s/20) * (1+1e-6f))",
        "1: (float)pow(10, s/20) * (1+1e-6f)",
        "2: powf(10.0f, s/20.0f) * (1+1e-6f)",
        "3: powf(10.0f, s*0.05f) * (1+1e-6f)",
        "4: expf(s * (float)(ln10/20)) * (1+1e-6f)",
        "5: expf(s * 0.115129255f) * (1+1e-6f)",
        "6: exp2f(s * (float)(log2(10)/20)) * (1+1e-6f)",
        "7: __exp10f(s / 20.0f) * (1+1e-6f)",
        "8: __exp10f(s * 0.05f) * (1+1e-6f)",
        "9: vvexpf(s*(ln10/20)) * (1+1e-6f)",
        "10: vvexp2f(s*(l2_10/20)) * (1+1e-6f)",
        "11: vvpowf(s/20, 10) * (1+1e-6f)",
        "12: (float)(exp(s*ln10/20)*(1+1e-6))",
        "13: (float)(pow(10, (D+30)/40)*(1+1e-6))",
        "14: (float)(pow(10, 0.5*(D+30)/20)*(1+1e-6)) [double D+30]",
        "15: expf(0.5f*(D+30)*0.11512925f) * (1+1e-6f)",
        "16: (float)pow(10, s/20) + 1e-6f * (float)pow(10, s/20)",
        "17: fmaf((float)pow(10,s/20), 1e-6f, (float)pow(10,s/20))",
        "18: fmaf(powf(10,s/20), 1e-6f, powf(10,s/20))",
        "19: powf(10.0f, (D+30.0f)/40.0f) * (1+1e-6f)",
        "20: (float)(pow(10, s/20) * 1.000001)",
    };
    for (int fm = 0; fm < 21; fm++) {
        int hits = 0, tot_blks = 0;
        for (int b = 0; b < nblk; b++) {
            size_t pos = (size_t)b * 512;
            size_t n = (pos + 512 <= N) ? 512 : (N - pos);
            float D0 = D_arr[b];
            float s = 0.5f * (D0 + 30.0f);
            if (s > 0.0f) s = 0.0f;
            if (s < -5.0f) s = -5.0f;
            float sf = 0.0f;
            int one_n = 1;
            if (fm == 0) sf = (float)(pow(10.0, (double)s / 20.0) * (double)(1.0f + 1e-6f));
            else if (fm == 1) sf = (float)pow(10.0, (double)s / 20.0) * (1.0f + 1e-6f);
            else if (fm == 2) sf = powf(10.0f, s / 20.0f) * (1.0f + 1e-6f);
            else if (fm == 3) sf = powf(10.0f, s * 0.05f) * (1.0f + 1e-6f);
            else if (fm == 4) sf = expf(s * (float)(M_LN10 / 20.0)) * (1.0f + 1e-6f);
            else if (fm == 5) sf = expf(s * 0.115129255f) * (1.0f + 1e-6f);
            else if (fm == 6) sf = exp2f(s * (float)(log2(10.0) / 20.0)) * (1.0f + 1e-6f);
            else if (fm == 7) sf = __exp10f(s / 20.0f) * (1.0f + 1e-6f);
            else if (fm == 8) sf = __exp10f(s * 0.05f) * (1.0f + 1e-6f);
            else if (fm == 9) { float a = s * (float)(M_LN10 / 20.0), y; vvexpf(&y, &a, &one_n); sf = y * (1.0f + 1e-6f); }
            else if (fm == 10) { float a = s * (float)(log2(10.0) / 20.0), y; vvexp2f(&y, &a, &one_n); sf = y * (1.0f + 1e-6f); }
            else if (fm == 11) { float a = s / 20.0f, ten = 10.0f, y; vvpowf(&y, &a, &ten, &one_n); sf = y * (1.0f + 1e-6f); }
            else if (fm == 12) sf = (float)(exp((double)s * M_LN10 / 20.0) * (double)(1.0f + 1e-6f));
            else if (fm == 13) { float s2 = D0 + 30.0f; if(s2>0)s2=0; if(s2<-10)s2=-10; sf = (float)(pow(10.0, (double)s2 / 40.0) * (double)(1.0f + 1e-6f)); }
            else if (fm == 14) { double sd = 0.5*((double)D0+30.0); if(sd>0)sd=0; if(sd<-5)sd=-5; sf = (float)(pow(10.0, sd / 20.0) * (double)(1.0f + 1e-6f)); }
            else if (fm == 15) sf = expf(s * 0.11512925f) * (1.0f + 1e-6f);
            else if (fm == 16) { float t = (float)pow(10.0, (double)s / 20.0); sf = t + 1e-6f * t; }
            else if (fm == 17) { float t = (float)pow(10.0, (double)s / 20.0); sf = fmaf(t, 1e-6f, t); }
            else if (fm == 18) { float t = powf(10.0f, s / 20.0f); sf = fmaf(t, 1e-6f, t); }
            else if (fm == 19) { float s2 = D0 + 30.0f; if(s2>0)s2=0; if(s2<-10)s2=-10; sf = powf(10.0f, s2 / 40.0f) * (1.0f + 1e-6f); }
            else if (fm == 20) sf = (float)(pow(10.0, (double)s / 20.0) * 1.000001);

            float inv_sf = 1.0f / sf;
            int bd = 0;
            for (size_t i = 0; i < n; i++) {
                for (int ch = 0; ch < 2; ch++) {
                    float u = in2[(pos+i)*2+ch] * sf;
                    if (u > clip) u = clip; else if (u < -clip) u = -clip;
                    float y; vDSP_vpoly(poly, 1, &u, 1, &y, 1, 1, 3);
                    y *= inv_sf;
                    if (f2u(y) != f2u(ref[(pos+i)*2+ch])) bd++;
                }
            }
            if (bd > 0) tot_blks++;
            for (int ci = 0; ci < n_clean; ci++) if (clean_blks[ci] == b && bd == 0) hits++;
        }
        printf("%-55s | clean_hits=%2d/17 | tot_blks=%3d\n", fnames[fm], hits, tot_blks);
    }
    return 0;
}
