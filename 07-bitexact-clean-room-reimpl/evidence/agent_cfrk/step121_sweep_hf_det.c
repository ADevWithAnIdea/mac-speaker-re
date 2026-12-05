#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static float read_f32_file(const char *path, float **out, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *buf = malloc((size_t)sz);
    fread(buf, 1, (size_t)sz, f);
    fclose(f);
    *out = buf;
    *n_out = (size_t)sz / sizeof(float);
    return 0;
}

static void butter_sec(double fc, double sr, double q, int hp, double out[5]) {
    double K = tan(M_PI * fc / sr);
    double norm = 1.0 / (1.0 + K / q + K * K);
    if (hp) { out[0] = norm; out[1] = -2.0 * norm; out[2] = norm; }
    else    { out[0] = K * K * norm; out[1] = 2.0 * out[0]; out[2] = out[0]; }
    out[3] = 2.0 * (K * K - 1.0) * norm;
    out[4] = (1.0 - K / q + K * K) * norm;
}

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    float *tone3 = NULL, *ref_hf = NULL;
    size_t n_tone3 = 0, n_ref = 0;
    read_f32_file("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &tone3, &n_tone3);
    read_f32_file("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &ref_hf, &n_ref);

    size_t n_frames = n_tone3 / 4;
    float *inL = malloc(n_frames * sizeof(float));
    float *inR = malloc(n_frames * sizeof(float));
    for (size_t i = 0; i < n_frames; i++) {
        inL[i] = tone3[4*i + 2];
        inR[i] = tone3[4*i + 3];
    }

    double coeffs[15];
    butter_sec(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 1.0 / 8.0)), 1, coeffs + 0);
    butter_sec(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 3.0 / 8.0)), 1, coeffs + 5);
    butter_sec(13000.0, 48000.0, 1.0 / sqrt(2.0), 0, coeffs + 10);
    vDSP_biquad_SetupD setupD = vDSP_biquad_CreateSetupD(coeffs, 3);
    vDSP_biquad_Setup setupF = vDSP_biquad_CreateSetup(coeffs, 3);

    float sat_poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float sat_clamp = u2f(0x403dc28f);

    /* Sweep combinations:
     * bq_mode: 0=vDSP_biquadD, 1=vDSP_biquad(f32)
     * dblk_mode: 0=f64 log10, 1=f32 log10f, 2=f32 20*log10f(rb/(rf+1e-6f)+1e-6f) with vDSP_rmsqv
     * sm_mode: 0=fmaf(omr, d-D, D), 1=r*D + omr*d, 2=double D
     * pow_mode: 0=f64 pow(10,s/20), 1=f32 powf(10,s/20), 2=f32 __exp10f(s*0.05f), 3=f32 expf(s*0.115129255f), 4=f32 powf(10,s*0.05f)
     * mul_mode: 0=(float)(S_det * (double)((float)bs + 1e-6f)), 1=(float)S_det * ((float)bs + 1e-6f), 2=(float)(S_det * (bs + 1e-6))
     */
    double d_in[512], d_out[512];
    float f_out[512], bufL[512], bufR[512], wL[512], wR[512];

    for (int bq_mode = 0; bq_mode < 2; bq_mode++)
    for (int dblk_mode = 0; dblk_mode < 3; dblk_mode++)
    for (int sm_mode = 0; sm_mode < 3; sm_mode++)
    for (int pow_mode = 0; pow_mode < 5; pow_mode++)
    for (int mul_mode = 0; mul_mode < 2; mul_mode++) {
        double delD[2][8] = {{0}};
        float delF[2][8] = {{0}};
        float det_Df = 0.0f;
        double det_Dd = 0.0;
        size_t total_nd = 0;
        int max_ulp = 0;

        for (size_t pos = 0; pos < n_frames; pos += 512) {
            size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
            const float *xL = inL + pos, *xR = inR + pos;
            float eL = 0, eR = 0, bL = 0, bR = 0;
            if (dblk_mode == 2) {
                vDSP_rmsqv(xL, 1, &eL, n); vDSP_rmsqv(xR, 1, &eR, n);
            } else {
                vDSP_svesq(xL, 1, &eL, n); vDSP_svesq(xR, 1, &eR, n);
            }
            if (bq_mode == 0) {
                for (size_t i = 0; i < n; i++) d_in[i] = (double)xL[i];
                vDSP_biquadD(setupD, delD[0], d_in, 1, d_out, 1, n);
                for (size_t i = 0; i < n; i++) f_out[i] = (float)d_out[i];
                if (dblk_mode == 2) vDSP_rmsqv(f_out, 1, &bL, n); else vDSP_svesq(f_out, 1, &bL, n);
                for (size_t i = 0; i < n; i++) d_in[i] = (double)xR[i];
                vDSP_biquadD(setupD, delD[1], d_in, 1, d_out, 1, n);
                for (size_t i = 0; i < n; i++) f_out[i] = (float)d_out[i];
                if (dblk_mode == 2) vDSP_rmsqv(f_out, 1, &bR, n); else vDSP_svesq(f_out, 1, &bR, n);
            } else {
                vDSP_biquad(setupF, delF[0], xL, 1, f_out, 1, n);
                if (dblk_mode == 2) vDSP_rmsqv(f_out, 1, &bL, n); else vDSP_svesq(f_out, 1, &bL, n);
                vDSP_biquad(setupF, delF[1], xR, 1, f_out, 1, n);
                if (dblk_mode == 2) vDSP_rmsqv(f_out, 1, &bR, n); else vDSP_svesq(f_out, 1, &bR, n);
            }

            float rms_full, rms_bp;
            if (dblk_mode == 2) {
                rms_full = sqrtf(0.5f * (eL * eL + eR * eR));
                rms_bp   = sqrtf(0.5f * (bL * bL + bR * bR));
            } else {
                rms_full = sqrtf((eL + eR) / (float)(2 * n));
                rms_bp   = sqrtf((bL + bR) / (float)(2 * n));
            }

            double d_blk_d;
            float d_blk_f;
            if (dblk_mode == 0) {
                d_blk_d = 20.0 * log10((double)rms_bp / ((double)rms_full + 1e-6) + 1e-6);
                d_blk_f = (float)d_blk_d;
            } else {
                d_blk_f = 20.0f * log10f(rms_bp / (rms_full + 1e-6f) + 1e-6f);
                d_blk_d = (double)d_blk_f;
            }

            float s_db_f;
            double s_db_d;
            if (sm_mode == 0) {
                float r = expf(-(float)n / (0.1f * 48000.0f));
                det_Df = fmaf(1.0f - r, d_blk_f - det_Df, det_Df);
                s_db_f = 0.5f * (det_Df + 30.0f);
                if (s_db_f > 0.0f) s_db_f = 0.0f;
                if (s_db_f < -5.0f) s_db_f = -5.0f;
                s_db_d = (double)s_db_f;
            } else if (sm_mode == 1) {
                float r = expf(-(float)n / (0.1f * 48000.0f));
                det_Df = r * det_Df + (1.0f - r) * d_blk_f;
                s_db_f = 0.5f * (det_Df + 30.0f);
                if (s_db_f > 0.0f) s_db_f = 0.0f;
                if (s_db_f < -5.0f) s_db_f = -5.0f;
                s_db_d = (double)s_db_f;
            } else {
                double r = exp(-(double)n / (0.1 * 48000.0));
                det_Dd = r * det_Dd + (1.0 - r) * d_blk_d;
                s_db_d = 0.5 * (det_Dd + 30.0);
                if (s_db_d > 0.0) s_db_d = 0.0;
                if (s_db_d < -5.0) s_db_d = -5.0;
                s_db_f = (float)s_db_d;
            }

            double S_det_d;
            float S_det_f;
            if (pow_mode == 0)      { S_det_d = pow(10.0, s_db_d / 20.0); S_det_f = (float)S_det_d; }
            else if (pow_mode == 1) { S_det_f = powf(10.0f, s_db_f / 20.0f); S_det_d = (double)S_det_f; }
            else if (pow_mode == 2) { S_det_f = __exp10f(s_db_f * 0.05f); S_det_d = (double)S_det_f; }
            else if (pow_mode == 3) { S_det_f = expf(s_db_f * 0.11512925464970229f); S_det_d = (double)S_det_f; }
            else                    { S_det_f = powf(10.0f, s_db_f * 0.05f); S_det_d = (double)S_det_f; }

            float sf = (mul_mode == 0)
                ? (float)(S_det_d * (double)(1.0f + 1e-6f))
                : (S_det_f * (1.0f + 1e-6f));
            float inv_sf = 1.0f / sf;

            for (size_t i = 0; i < n; i++) {
                float uL = xL[i] * sf; if (uL > sat_clamp) uL = sat_clamp; else if (uL < -sat_clamp) uL = -sat_clamp;
                float uR = xR[i] * sf; if (uR > sat_clamp) uR = sat_clamp; else if (uR < -sat_clamp) uR = -sat_clamp;
                bufL[i] = uL; bufR[i] = uR;
            }
            vDSP_vpoly(sat_poly, 1, bufL, 1, wL, 1, n, 3);
            vDSP_vpoly(sat_poly, 1, bufR, 1, wR, 1, n, 3);
            for (size_t i = 0; i < n; i++) {
                float yL = wL[i] * inv_sf, yR = wR[i] * inv_sf;
                float rL = ref_hf[(pos + i)*2 + 0], rR = ref_hf[(pos + i)*2 + 1];
                if (f2u(yL) != f2u(rL)) {
                    total_nd++;
                    int u = abs((int)f2u(yL) - (int)f2u(rL));
                    if (u > max_ulp) max_ulp = u;
                }
                if (f2u(yR) != f2u(rR)) {
                    total_nd++;
                    int u = abs((int)f2u(yR) - (int)f2u(rR));
                    if (u > max_ulp) max_ulp = u;
                }
            }
        }
        if (total_nd < 45000) {
            printf("bq=%d dblk=%d sm=%d pow=%d mul=%d -> nd=%zu max_ulp=%d\n",
                   bq_mode, dblk_mode, sm_mode, pow_mode, mul_mode, total_nd, max_ulp);
        }
    }
    return 0;
}
