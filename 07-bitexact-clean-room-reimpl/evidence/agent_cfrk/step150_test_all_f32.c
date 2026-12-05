#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Apple's 3-tier vectorized TDF-II biquad (exact from stage10a_lsm_poff.c) */
typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} LsmBiquad;

static void lsm_bq_init(LsmBiquad *bq, double b0d, double b1d, double b2d, double a1d, double a2d) {
    float b0 = (float)b0d, b1 = (float)b1d, b2 = (float)b2d, a1 = (float)a1d, a2 = (float)a2d;
    bq->b0 = b0; bq->b1 = b1; bq->b2 = b2; bq->a1 = a1; bq->a2 = a2;
    double d_b0 = b0, d_b1 = b1, d_b2 = b2, d_a1 = a1, d_a2 = a2;
    double H[8], C1[8], C2[8];
    double s1 = 0.0, s2 = 0.0;
    for (int k = 0; k < 8; k++) {
        double x = (k == 0) ? 1.0 : 0.0;
        double y = d_b0 * x + s1;
        s1 = d_b1 * x - d_a1 * y + s2;
        s2 = d_b2 * x - d_a2 * y;
        H[k] = y;
    }
    s1 = 1.0; s2 = 0.0;
    for (int k = 0; k < 8; k++) {
        double y = s1;
        s1 = -d_a1 * y + s2;
        s2 = -d_a2 * y;
        C1[k] = y;
    }
    s1 = 0.0; s2 = 1.0;
    for (int k = 0; k < 8; k++) {
        double y = s1;
        s1 = -d_a1 * y + s2;
        s2 = -d_a2 * y;
        C2[k] = y;
    }
    for (int k = 0; k < 8; k++) {
        bq->H[k] = (float)H[k];
        bq->C1[k] = (float)C1[k];
        bq->C2[k] = (float)C2[k];
    }
    bq->z1 = 0.0f; bq->z2 = 0.0f;
}

static void lsm_bq_process(LsmBiquad *bq, const float *x, float *y, size_t n) {
    const float *H = bq->H, *C1 = bq->C1, *C2 = bq->C2;
    const float b0 = bq->b0, b1 = bq->b1, b2 = bq->b2, a1 = bq->a1, a2 = bq->a2;
    float z1 = bq->z1, z2 = bq->z2;
    size_t i = 0;
    while (i + 8 <= n) {
        float x0=x[i], x1=x[i+1], x2=x[i+2], x3=x[i+3], x4=x[i+4], x5=x[i+5], x6=x[i+6], x7=x[i+7];
        float o0 = fmaf(C2[0], z2, fmaf(C1[0], z1, H[0]*x0));
        float o1 = fmaf(C2[1], z2, fmaf(C1[1], z1, fmaf(H[0], x1, H[1]*x0)));
        float o2 = fmaf(C2[2], z2, fmaf(C1[2], z1, fmaf(H[0], x2, fmaf(H[1], x1, H[2]*x0))));
        float o3 = fmaf(C2[3], z2, fmaf(C1[3], z1, fmaf(H[0], x3, fmaf(H[1], x2, fmaf(H[2], x1, H[3]*x0)))));
        float A4 = fmaf(C1[4], z1, fmaf(H[1], x3, fmaf(H[2], x2, fmaf(H[3], x1, H[4]*x0))));
        float B4 = fmaf(C2[4], z2, H[0]*x4);
        float o4 = A4 + B4;
        float A5 = fmaf(C1[5], z1, fmaf(H[2], x3, fmaf(H[3], x2, fmaf(H[4], x1, H[5]*x0))));
        float B5 = fmaf(H[0], x5, fmaf(C2[5], z2, H[1]*x4));
        float o5 = A5 + B5;
        float A6 = fmaf(C1[6], z1, fmaf(H[3], x3, fmaf(H[4], x2, fmaf(H[5], x1, H[6]*x0))));
        float B6 = fmaf(H[0], x6, fmaf(H[1], x5, fmaf(C2[6], z2, H[2]*x4)));
        float o6 = A6 + B6;
        float A7 = fmaf(C1[7], z1, fmaf(H[4], x3, fmaf(H[5], x2, fmaf(H[6], x1, H[7]*x0))));
        float B7 = fmaf(H[0], x7, fmaf(H[1], x6, fmaf(H[2], x5, fmaf(C2[7], z2, H[3]*x4))));
        float o7 = A7 + B7;
        y[i]=o0; y[i+1]=o1; y[i+2]=o2; y[i+3]=o3; y[i+4]=o4; y[i+5]=o5; y[i+6]=o6; y[i+7]=o7;
        z1 = fmaf(-a1, o7, fmaf(-a2, o6, fmaf(b1, x7, b2*x6)));
        z2 = fmaf(-a2, o7, b2*x7);
        i += 8;
    }
    while (i < n) {
        float xi = x[i];
        float out = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * out);
        y[i] = out;
        i++;
    }
    bq->z1 = z1; bq->z2 = z2;
}

static void butter_sec(double fc, double sr, double q, int hp, double out[5]) {
    double K = tan(M_PI * fc / sr);
    double norm = 1.0 / (1.0 + K / q + K * K);
    if (hp) { out[0] = norm; out[1] = -2.0 * norm; out[2] = norm; }
    else    { out[0] = K * K * norm; out[1] = 2.0 * out[0]; out[2] = out[0]; }
    out[3] = 2.0 * (K * K - 1.0) * norm;
    out[4] = (1.0 - K / q + K * K) * norm;
}

static void read_f32(const char *path, float **out, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    *out = malloc((size_t)sz); fread(*out, 1, (size_t)sz, f); fclose(f);
    *n_out = (size_t)sz / 4;
}

int main(void) {
    /* TEST 1: HF sat_only os=0 de=0 with LsmBiquad (3-tier) vs vDSP_biquadD vs vDSP_biquad! */
    float *tone3, *ref_hf;
    size_t nt, nr;
    read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &tone3, &nt);
    read_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &ref_hf, &nr);
    size_t n_frames = nt / 4;
    float *inL = malloc(n_frames * 4), *inR = malloc(n_frames * 4);
    for (size_t i = 0; i < n_frames; i++) { inL[i] = tone3[4*i+2]; inR[i] = tone3[4*i+3]; }

    double coeffs[15];
    butter_sec(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 1.0 / 8.0)), 1, coeffs + 0);
    butter_sec(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 3.0 / 8.0)), 1, coeffs + 5);
    butter_sec(13000.0, 48000.0, 1.0 / sqrt(2.0), 0, coeffs + 10);

    LsmBiquad lbq[2][3];
    for (int c = 0; c < 2; c++)
        for (int s = 0; s < 3; s++)
            lsm_bq_init(&lbq[c][s], coeffs[5*s], coeffs[5*s+1], coeffs[5*s+2], coeffs[5*s+3], coeffs[5*s+4]);

    float sat_poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float sat_clamp = u2f(0x403dc28f);
    float det_D = 0.0f;
    size_t nd_lsm = 0;
    float t1[512], t2[512], bufL[512], bufR[512], wL[512], wR[512];
    for (size_t pos = 0; pos < n_frames; pos += 512) {
        size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
        const float *xL = inL + pos, *xR = inR + pos;
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(xL, 1, &eL, n); vDSP_svesq(xR, 1, &eR, n);
        lsm_bq_process(&lbq[0][0], xL, t1, n);
        lsm_bq_process(&lbq[0][1], t1, t2, n);
        lsm_bq_process(&lbq[0][2], t2, t1, n);
        vDSP_svesq(t1, 1, &bL, n);
        lsm_bq_process(&lbq[1][0], xR, t1, n);
        lsm_bq_process(&lbq[1][1], t1, t2, n);
        lsm_bq_process(&lbq[1][2], t2, t1, n);
        vDSP_svesq(t1, 1, &bR, n);

        float rms_full = sqrtf((eL + eR) / (float)(2 * n));
        float rms_bp   = sqrtf((bL + bR) / (float)(2 * n));
        float d_blk = (float)(20.0 * log10((double)rms_bp / ((double)rms_full + 1e-6) + 1e-6));
        float r_blk = expf(-(float)n / (0.1f * 48000.0f));
        det_D = fmaf(1.0f - r_blk, d_blk - det_D, det_D);
        float s_db = 0.5f * (det_D + 30.0f);
        if (s_db > 0.0f) s_db = 0.0f;
        if (s_db < -5.0f) s_db = -5.0f;
        float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
        float inv_sf = 1.0f / sf;
        for (size_t i = 0; i < n; i++) {
            float uL = xL[i] * sf; if (uL > sat_clamp) uL = sat_clamp; else if (uL < -sat_clamp) uL = -sat_clamp;
            float uR = xR[i] * sf; if (uR > sat_clamp) uR = sat_clamp; else if (uR < -sat_clamp) uR = -sat_clamp;
            bufL[i] = uL; bufR[i] = uR;
        }
        vDSP_vpoly(sat_poly, 1, bufL, 1, wL, 1, n, 3);
        vDSP_vpoly(sat_poly, 1, bufR, 1, wR, 1, n, 3);
        for (size_t i = 0; i < n; i++) {
            if (f2u(wL[i] * inv_sf) != f2u(ref_hf[(pos+i)*2])) nd_lsm++;
            if (f2u(wR[i] * inv_sf) != f2u(ref_hf[(pos+i)*2+1])) nd_lsm++;
        }
    }
    printf("=== TEST 1: HF sat_only os=0 de=0 with LsmBiquad ===\n  nd = %zu / 1226268\n", nd_lsm);

    /* TEST 2: 2x OS float32 direct-form vs FMA vs polyphase on unit impulse k=-1 vs k=+1! */
    const double OS1_HALF[25] = {
         0.374998167176,  0.291651955510,  0.108866106979, -0.037677627937, -0.069645154170,
        -0.019767324238,  0.027728307707,  0.027784964698,  0.000000000157, -0.016353279873,
        -0.009512522130,  0.003869723968,  0.007495188318,  0.002090506642, -0.002760504190,
        -0.002519486642, -0.000000006711,  0.001131460270,  0.000551500330, -0.000182145725,
        -0.000275706858, -0.000057197680,  0.000052391563,  0.000029740387, -0.000000003719
    };
    float h49[49];
    for (int i = 0; i < 49; i++) h49[i] = (float)OS1_HALF[abs(i - 24)];
    printf("\n=== TEST 2: 2x OS float32 autocorrelation k=-1 vs k=+1 ===\n");
    printf("  Oracle: k=-1: 0x3e7fbfab (+0.2497545928)  k=+1: 0x3e7fbfa8 (+0.2497545481)  du=-3\n");
    for (int mode = 0; mode < 4; mode++) {
        float y[49] = {0};
        for (int k = -24; k <= 24; k++) {
            float s = 0.0f;
            for (int m = 0; m < 49; m++) {
                int j = 2*(24 + k) - m;
                if (j >= 0 && j < 49) {
                    float a = h49[m], b = 2.0f * h49[j];
                    if (mode == 0) s += a * b;
                    else if (mode == 1) s = fmaf(a, b, s);
                }
            }
            if (mode == 2 || mode == 3) {
                s = 0.0f;
                for (int m = 48; m >= 0; m--) {
                    int j = 2*(24 + k) - m;
                    if (j >= 0 && j < 49) {
                        float a = h49[m], b = 2.0f * h49[j];
                        if (mode == 2) s += a * b;
                        else s = fmaf(a, b, s);
                    }
                }
            }
            y[24 + k] = s;
        }
        printf("  mode %d: k=-1: 0x%08x (%.10f)  k=+1: 0x%08x (%.10f)  du=%+d\n",
               mode, f2u(y[23]), y[23], f2u(y[25]), y[25], (int)f2u(y[25]) - (int)f2u(y[23]));
    }
    return 0;
}
