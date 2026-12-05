#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void butter_sec_d(double fc, double sr, double q, int hp, double out[5]) {
    double K = tan(M_PI * fc / sr);
    double norm = 1.0 / (1.0 + K / q + K * K);
    if (hp) { out[0] = norm; out[1] = -2.0 * norm; out[2] = norm; }
    else    { out[0] = K * K * norm; out[1] = 2.0 * out[0]; out[2] = out[0]; }
    out[3] = 2.0 * (K * K - 1.0) * norm;
    out[4] = (1.0 - K / q + K * K) * norm;
}

static void butter_sec_f(float fc, float sr, float q, int hp, double out[5]) {
    float K = tanf((float)M_PI * fc / sr);
    float norm = 1.0f / (1.0f + K / q + K * K);
    float b0 = (hp ? 1.0f : (K * K)) * norm;
    float b1 = (hp ? -2.0f : 2.0f) * b0;
    float a1 = 2.0f * (K * K - 1.0f) * norm;
    float a2 = (1.0f - K / q + K * K) * norm;
    out[0] = b0; out[1] = b1; out[2] = b0; out[3] = a1; out[4] = a2;
}

typedef struct { float b0,b1,b2,a1,a2,z1,z2; } SBqF;
static void sbqf_proc_tdf2(SBqF *b, const float *x, float *y, size_t n, int fma) {
    float b0=b->b0, b1=b->b1, b2=b->b2, a1=b->a1, a2=b->a2, z1=b->z1, z2=b->z2;
    for (size_t i = 0; i < n; i++) {
        float xi = x[i], o;
        if (!fma) { o = b0*xi + z1; z1 = b1*xi - a1*o + z2; z2 = b2*xi - a2*o; }
        else      { o = fmaf(b0,xi,z1); z1 = fmaf(-a1,o,fmaf(b1,xi,z2)); z2 = fmaf(b2,xi,-a2*o); }
        y[i] = o;
    }
    b->z1 = z1; b->z2 = z2;
}
static void sbqf_proc_df1(SBqF *b, const float *x, float *y, size_t n) {
    /* z1=x1, z2=x2; reuse a1,a2? No, need 4 states */
    (void)b; (void)x; (void)y; (void)n;
}
typedef struct { float b0,b1,b2,a1,a2,x1,x2,y1,y2; } DF1F;
static void df1_proc(DF1F *b, const float *x, float *y, size_t n, int fma) {
    float b0=b->b0,b1=b->b1,b2=b->b2,a1=b->a1,a2=b->a2;
    float x1=b->x1,x2=b->x2,y1=b->y1,y2=b->y2;
    for (size_t i = 0; i < n; i++) {
        float xi = x[i], o;
        if (!fma) o = b0*xi + b1*x1 + b2*x2 - a1*y1 - a2*y2;
        else      o = fmaf(-a2,y2,fmaf(-a1,y1,fmaf(b2,x2,fmaf(b1,x1,b0*xi))));
        x2=x1; x1=xi; y2=y1; y1=o; y[i]=o;
    }
    b->x1=x1; b->x2=x2; b->y1=y1; b->y2=y2;
}
typedef struct { float b0,b1,b2,a1,a2,w1,w2; } DF2F;
static void df2_proc(DF2F *b, const float *x, float *y, size_t n, int fma) {
    float b0=b->b0,b1=b->b1,b2=b->b2,a1=b->a1,a2=b->a2,w1=b->w1,w2=b->w2;
    for (size_t i = 0; i < n; i++) {
        float xi = x[i], w, o;
        if (!fma) { w = xi - a1*w1 - a2*w2; o = b0*w + b1*w1 + b2*w2; }
        else      { w = fmaf(-a2,w2,fmaf(-a1,w1,xi)); o = fmaf(b2,w2,fmaf(b1,w1,b0*w)); }
        w2=w1; w1=w; y[i]=o;
    }
    b->w1=w1; b->w2=w2;
}

static void read_f32(const char *path, float **out, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    *out = malloc((size_t)sz); fread(*out, 1, (size_t)sz, f); fclose(f);
    *n_out = (size_t)sz / 4;
}

/* Test on BOTH: (A) 20Hz bs=128 blk 11..14 (targets: 0x3f6b2b91, 0x3f4db679, 0x3f34979f, 0x3f1f13dd)
 * AND (B) system_sounds HF sat_only os=0 de=0! */
int main(void) {
    float *tone3, *ref_hf;
    size_t nt, nr;
    read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &tone3, &nt);
    read_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &ref_hf, &nr);
    size_t n_frames = nt / 4;
    float *inL = malloc(n_frames * 4), *inR = malloc(n_frames * 4);
    for (size_t i = 0; i < n_frames; i++) { inL[i] = tone3[4*i+2]; inR[i] = tone3[4*i+3]; }

    /* Build 20Hz test signal (17 blocks of 128) */
    float s20[17 * 128] = {0};
    for (int i = 10 * 128; i < 17 * 128; i++)
        s20[i] = (float)(0.5 * sin(2.0 * M_PI * 20.0 * (i - 10*128) / 48000.0));
    const uint32_t tgt20[4] = { 0x3f6b2b91, 0x3f4db679, 0x3f34979f, 0x3f1f13dd };

    float sat_poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float sat_clamp = u2f(0x403dc28f);

    /* Sweep:
     * coef_mode: 0=double, 1=float32
     * order_mode: 0=(7kQ0, 7kQ1, 13k), 1=(7kQ1, 7kQ0, 13k), 2=(13k, 7kQ0, 7kQ1), 3=(13k, 7kQ1, 7kQ0)
     * impl: 0=vDSP_biquad(3sec), 1=3x vDSP_biquad(1sec), 2=TDF2_nofma, 3=TDF2_fma, 4=DF1_nofma, 5=DF1_fma, 6=DF2_nofma, 7=DF2_fma
     */
    const char *impl_names[] = {"vDSP3", "3xvDSP1", "TDF2", "TDF2fma", "DF1", "DF1fma", "DF2", "DF2fma"};
    for (int coef_mode = 0; coef_mode < 2; coef_mode++)
    for (int order_mode = 0; order_mode < 4; order_mode++)
    for (int impl = 0; impl < 8; impl++) {
        double secs[3][5];
        double q0 = 1.0 / (2.0 * cos(M_PI * 1.0 / 8.0));
        double q1 = 1.0 / (2.0 * cos(M_PI * 3.0 / 8.0));
        double ql = 1.0 / sqrt(2.0);
        if (coef_mode == 0) {
            butter_sec_d(7000.0, 48000.0, q0, 1, secs[0]);
            butter_sec_d(7000.0, 48000.0, q1, 1, secs[1]);
            butter_sec_d(13000.0, 48000.0, ql, 0, secs[2]);
        } else {
            butter_sec_f(7000.0f, 48000.0f, (float)q0, 1, secs[0]);
            butter_sec_f(7000.0f, 48000.0f, (float)q1, 1, secs[1]);
            butter_sec_f(13000.0f, 48000.0f, (float)ql, 0, secs[2]);
        }
        int perm[4][3] = {{0,1,2},{1,0,2},{2,0,1},{2,1,0}};
        double c15[15];
        for (int s = 0; s < 3; s++) memcpy(c15 + 5*s, secs[perm[order_mode][s]], 5 * sizeof(double));

        /* First run on 20Hz bs=128 — FAST! */
        vDSP_biquad_Setup setup3 = vDSP_biquad_CreateSetup(c15, 3);
        vDSP_biquad_Setup setup1[3];
        for (int s = 0; s < 3; s++) setup1[s] = vDSP_biquad_CreateSetup(c15 + 5*s, 1);
        float del3[8] = {0}, del1[3][4] = {{0}};
        SBqF sbq[3]; DF1F df1[3]; DF2F df2[3];
        for (int s = 0; s < 3; s++) {
            float b0=(float)c15[5*s], b1=(float)c15[5*s+1], b2=(float)c15[5*s+2], a1=(float)c15[5*s+3], a2=(float)c15[5*s+4];
            sbq[s] = (SBqF){b0,b1,b2,a1,a2,0,0};
            df1[s] = (DF1F){b0,b1,b2,a1,a2,0,0,0,0};
            df2[s] = (DF2F){b0,b1,b2,a1,a2,0,0};
        }
        float det_D = 0.0f;
        int du20[4] = {0};
        float tmpA[128], tmpB[128];
        for (int b = 0; b < 15; b++) {
            const float *x = s20 + b * 128;
            float e = 0, bp = 0;
            vDSP_svesq(x, 1, &e, 128);
            if (impl == 0) vDSP_biquad(setup3, del3, x, 1, tmpA, 1, 128);
            else if (impl == 1) {
                vDSP_biquad(setup1[0], del1[0], x, 1, tmpA, 1, 128);
                vDSP_biquad(setup1[1], del1[1], tmpA, 1, tmpB, 1, 128);
                vDSP_biquad(setup1[2], del1[2], tmpB, 1, tmpA, 1, 128);
            } else if (impl == 2 || impl == 3) {
                sbqf_proc_tdf2(&sbq[0], x, tmpA, 128, impl==3);
                sbqf_proc_tdf2(&sbq[1], tmpA, tmpB, 128, impl==3);
                sbqf_proc_tdf2(&sbq[2], tmpB, tmpA, 128, impl==3);
            } else if (impl == 4 || impl == 5) {
                df1_proc(&df1[0], x, tmpA, 128, impl==5);
                df1_proc(&df1[1], tmpA, tmpB, 128, impl==5);
                df1_proc(&df1[2], tmpB, tmpA, 128, impl==5);
            } else {
                df2_proc(&df2[0], x, tmpA, 128, impl==7);
                df2_proc(&df2[1], tmpA, tmpB, 128, impl==7);
                df2_proc(&df2[2], tmpB, tmpA, 128, impl==7);
            }
            vDSP_svesq(tmpA, 1, &bp, 128);
            float rf = sqrtf((e + e) / 256.0f), rb = sqrtf((bp + bp) / 256.0f);
            float d_blk = (float)(20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6));
            float r = expf(-128.0f / 4800.0f);
            det_D = fmaf(1.0f - r, d_blk - det_D, det_D);
            float s_db = 0.5f * (det_D + 30.0f);
            if (s_db > 0.0f) s_db = 0.0f; if (s_db < -5.0f) s_db = -5.0f;
            float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
            if (b >= 11 && b <= 14) du20[b - 11] = (int)f2u(sf) - (int)tgt20[b - 11];
        }
        int max_du20 = 0;
        for (int k = 0; k < 4; k++) if (abs(du20[k]) > max_du20) max_du20 = abs(du20[k]);
        if (max_du20 < 2000 || (coef_mode == 0 && order_mode == 0)) {
            printf("c=%d ord=%d %-7s: du20=[%+5d,%+5d,%+5d,%+5d]",
                   coef_mode, order_mode, impl_names[impl], du20[0], du20[1], du20[2], du20[3]);
            /* Also evaluate full system_sounds if promising! */
            if (max_du20 < 500) {
                float del3s[2][8] = {{0}}, del1s[2][3][4] = {{{0}}};
                SBqF sbqs[2][3]; DF1F df1s[2][3]; DF2F df2s[2][3];
                for (int c = 0; c < 2; c++) for (int s = 0; s < 3; s++) {
                    float b0=(float)c15[5*s], b1=(float)c15[5*s+1], b2=(float)c15[5*s+2], a1=(float)c15[5*s+3], a2=(float)c15[5*s+4];
                    sbqs[c][s] = (SBqF){b0,b1,b2,a1,a2,0,0};
                    df1s[c][s] = (DF1F){b0,b1,b2,a1,a2,0,0,0,0};
                    df2s[c][s] = (DF2F){b0,b1,b2,a1,a2,0,0};
                }
                float dD = 0.0f;
                size_t nd = 0;
                float tA[512], tB[512], bL[512], bR[512], wL[512], wR[512];
                for (size_t pos = 0; pos < n_frames; pos += 512) {
                    size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
                    const float *xL = inL + pos, *xR = inR + pos;
                    float eL=0, eR=0, bLs=0, bRs=0;
                    vDSP_svesq(xL, 1, &eL, n); vDSP_svesq(xR, 1, &eR, n);
                    for (int c = 0; c < 2; c++) {
                        const float *xc = c ? xR : xL;
                        if (impl == 0) vDSP_biquad(setup3, del3s[c], xc, 1, tA, 1, n);
                        else if (impl == 1) {
                            vDSP_biquad(setup1[0], del1s[c][0], xc, 1, tA, 1, n);
                            vDSP_biquad(setup1[1], del1s[c][1], tA, 1, tB, 1, n);
                            vDSP_biquad(setup1[2], del1s[c][2], tB, 1, tA, 1, n);
                        } else if (impl == 2 || impl == 3) {
                            sbqf_proc_tdf2(&sbqs[c][0], xc, tA, n, impl==3);
                            sbqf_proc_tdf2(&sbqs[c][1], tA, tB, n, impl==3);
                            sbqf_proc_tdf2(&sbqs[c][2], tB, tA, n, impl==3);
                        } else if (impl == 4 || impl == 5) {
                            df1_proc(&df1s[c][0], xc, tA, n, impl==5);
                            df1_proc(&df1s[c][1], tA, tB, n, impl==5);
                            df1_proc(&df1s[c][2], tB, tA, n, impl==5);
                        } else {
                            df2_proc(&df2s[c][0], xc, tA, n, impl==7);
                            df2_proc(&df2s[c][1], tA, tB, n, impl==7);
                            df2_proc(&df2s[c][2], tB, tA, n, impl==7);
                        }
                        vDSP_svesq(tA, 1, c ? &bRs : &bLs, n);
                    }
                    float rf = sqrtf((eL + eR) / (float)(2 * n));
                    float rb = sqrtf((bLs + bRs) / (float)(2 * n));
                    float d_blk = (float)(20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6));
                    float r = expf(-(float)n / 4800.0f);
                    dD = fmaf(1.0f - r, d_blk - dD, dD);
                    float s_db = 0.5f * (dD + 30.0f);
                    if (s_db > 0.0f) s_db = 0.0f; if (s_db < -5.0f) s_db = -5.0f;
                    float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
                    float inv_sf = 1.0f / sf;
                    for (size_t i = 0; i < n; i++) {
                        float uL = xL[i] * sf; if (uL > sat_clamp) uL = sat_clamp; else if (uL < -sat_clamp) uL = -sat_clamp;
                        float uR = xR[i] * sf; if (uR > sat_clamp) uR = sat_clamp; else if (uR < -sat_clamp) uR = -sat_clamp;
                        bL[i] = uL; bR[i] = uR;
                    }
                    vDSP_vpoly(sat_poly, 1, bL, 1, wL, 1, n, 3);
                    vDSP_vpoly(sat_poly, 1, bR, 1, wR, 1, n, 3);
                    for (size_t i = 0; i < n; i++) {
                        if (f2u(wL[i] * inv_sf) != f2u(ref_hf[(pos+i)*2])) nd++;
                        if (f2u(wR[i] * inv_sf) != f2u(ref_hf[(pos+i)*2+1])) nd++;
                    }
                }
                printf("  -> sys_sounds nd=%zu/1226268", nd);
            }
            printf("\n");
        }
        vDSP_biquad_DestroySetup(setup3);
        for (int s = 0; s < 3; s++) vDSP_biquad_DestroySetup(setup1[s]);
    }
    return 0;
}
