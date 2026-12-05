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

static void compute_deesser_coeffs(double freq, double strength, double Q, double sr,
                                   double pre[5], double post[5]) {
    double w0 = 2.0 * M_PI * freq / sr;
    double G  = pow(10.0, strength / 20.0);
    double sig = w0 / (2.0 * Q);
    double disc_p = w0 * w0 - sig * sig;
    double a1_b = -2.0 * exp(-sig) * cos(sqrt(disc_p));
    double a2_b = exp(-2.0 * sig);
    double s32 = sqrt(3.0) * 0.5;
    double r1 = 1.0 + 0.5 * a1_b - 0.5 * a2_b, i1 = s32 * (a1_b + a2_b);
    double r2 = 1.0 - 0.5 * a1_b - 0.5 * a2_b, i2 = s32 * (a1_b - a2_b);
    double A1 = r1 * r1 + i1 * i1, A2 = r2 * r2 + i2 * i2;
    double w1 = M_PI / 3.0, w2 = 2.0 * M_PI / 3.0;
    double d1 = w0 * w0 - w1 * w1, d2 = w0 * w0 - w2 * w2;
    double n1 = w0 * w1 * G / Q, k1 = w0 * w1 / Q;
    double n2 = w0 * w2 * G / Q, k2 = w0 * w2 / Q;
    double h1_sq = (d1 * d1 + n1 * n1) / (d1 * d1 + k1 * k1);
    double h2_sq = (d2 * d2 + n2 * n2) / (d2 * d2 + k2 * k2);
    double s0 = 1.0 + a1_b + a2_b;
    double M0 = s0 * s0, M1 = A1 * h1_sq, M2 = A2 * h2_sq;
    double B1 = M0 - 2.0 * M1 + 2.0 * M2;
    double B2 = 2.0 * M1 - (4.0 / 3.0) * M0 - (2.0 / 3.0) * M2;
    double sB1 = sqrt(B1);
    double W = 0.5 * (s0 + sB1), b1_b = 0.5 * (s0 - sB1);
    double b0_b = 0.5 * (W + sqrt(W * W + B2)), b2_b = W - b0_b;
    post[0] = b0_b; post[1] = b1_b; post[2] = b2_b; post[3] = a1_b; post[4] = a2_b;
    pre[0] = 1.0 / b0_b; pre[1] = a1_b / b0_b; pre[2] = a2_b / b0_b; pre[3] = b1_b / b0_b; pre[4] = b2_b / b0_b;
}

static void read_f32(const char *path, float **out, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    *out = malloc((size_t)sz); fread(*out, 1, (size_t)sz, f); fclose(f);
    *n_out = (size_t)sz / 4;
}

int main(void) {
    /* 1. Test DeEsser flav=0 unit impulse with vDSP_biquadm! */
    printf("=== 1. DeEsser flav=0 unit impulse with vDSP_biquadm(1sec, 2ch) ===\n");
    printf("  Oracle bs1[100..105]: 3f800000 322925ba 32841208 32266ec0 3222b65a b1f59da4\n");
    printf("  Oracle bs1[111..112]: 30c8c132 30e20e8a | Oracle bs2[111..112]: afdcfb38 30441d14\n");
    double pre[5], post[5];
    compute_deesser_coeffs(10000.0, 12.0, 1.0, 48000.0, pre, post);
    double pre2[10], post2[10];
    memcpy(pre2, pre, 40); memcpy(pre2+5, pre, 40);
    memcpy(post2, post, 40); memcpy(post2+5, post, 40);
    vDSP_biquadm_Setup sp = vDSP_biquadm_CreateSetup(pre2, 1, 2);
    vDSP_biquadm_Setup sb = vDSP_biquadm_CreateSetup(post2, 1, 2);
    for (int bi = 0; bi < 2; bi++) {
        int bs = bi ? 2 : 1;
        float xL[256]={0}, xR[256]={0}, mL[256]={0}, mR[256]={0}, yL[256]={0}, yR[256]={0};
        xL[100] = 1.0f;
        vDSP_biquadm_ResetState(sp); vDSP_biquadm_ResetState(sb);
        for (int p = 0; p < 256; p += bs) {
            const float *in1[2] = {xL+p, xR+p}; float *o1[2] = {mL+p, mR+p};
            vDSP_biquadm(sp, in1, 1, o1, 1, (vDSP_Length)bs);
            const float *in2[2] = {mL+p, mR+p}; float *o2[2] = {yL+p, yR+p};
            vDSP_biquadm(sb, in2, 1, o2, 1, (vDSP_Length)bs);
        }
        printf("  biquadm bs=%d [100..105]: %08x %08x %08x %08x %08x %08x | [111..112]: %08x %08x\n",
               bs, f2u(yL[100]), f2u(yL[101]), f2u(yL[102]), f2u(yL[103]), f2u(yL[104]), f2u(yL[105]),
               f2u(yL[111]), f2u(yL[112]));
    }

    /* 2. Test HF sat_only os=0 de=0 with vDSP_biquadm (ALL 4 section orders + 3x1sec vs 1x3sec) on 20Hz & system_sounds! */
    printf("\n=== 2. HF detector with vDSP_biquadm (2ch) on 20Hz bs=128 & system_sounds ===\n");
    float *tone3, *ref_hf;
    size_t nt, nr;
    read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &tone3, &nt);
    read_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &ref_hf, &nr);
    size_t n_frames = nt / 4;
    float *inL = malloc(n_frames * 4), *inR = malloc(n_frames * 4);
    for (size_t i = 0; i < n_frames; i++) { inL[i] = tone3[4*i+2]; inR[i] = tone3[4*i+3]; }

    float s20[17 * 128] = {0};
    for (int i = 10 * 128; i < 17 * 128; i++)
        s20[i] = (float)(0.5 * sin(2.0 * M_PI * 20.0 * (i - 10*128) / 48000.0));
    const uint32_t tgt20[4] = { 0x3f6b2b91, 0x3f4db679, 0x3f34979f, 0x3f1f13dd };
    float sat_poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float sat_clamp = u2f(0x403dc28f);

    double secs[3][5];
    butter_sec_d(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 1.0 / 8.0)), 1, secs[0]);
    butter_sec_d(7000.0, 48000.0, 1.0 / (2.0 * cos(M_PI * 3.0 / 8.0)), 1, secs[1]);
    butter_sec_d(13000.0, 48000.0, 1.0 / sqrt(2.0), 0, secs[2]);
    int perms[4][3] = {{0,1,2},{1,0,2},{2,0,1},{2,1,0}};

    for (int ord = 0; ord < 4; ord++)
    for (int split = 0; split < 3; split++) {
        /* split 0: 1x vDSP_biquadm(3sec, 2ch)
         * split 1: 2x vDSP_biquadm (HPF 2sec + LPF 1sec)
         * split 2: 3x vDSP_biquadm(1sec, 2ch) */
        double c30[30];
        for (int s = 0; s < 3; s++) {
            /* vDSP_biquadm coeffs order: for section s, channel 0..M-1: 5 doubles each! */
            memcpy(c30 + (s * 2 + 0) * 5, secs[perms[ord][s]], 40);
            memcpy(c30 + (s * 2 + 1) * 5, secs[perms[ord][s]], 40);
        }
        vDSP_biquadm_Setup sm3 = vDSP_biquadm_CreateSetup(c30, 3, 2);
        vDSP_biquadm_Setup sm2 = vDSP_biquadm_CreateSetup(c30, 2, 2);
        vDSP_biquadm_Setup sm1[3];
        for (int s = 0; s < 3; s++) sm1[s] = vDSP_biquadm_CreateSetup(c30 + s * 10, 1, 2);

        /* Run 20Hz bs=128 */
        float det_D = 0.0f;
        int du20[4] = {0};
        float oL[512], oR[512], mL[512], mR[512];
        for (int b = 0; b < 15; b++) {
            const float *x = s20 + b * 128;
            const float *ins[2] = {x, x}; float *outs[2] = {oL, oR}; float *mids[2] = {mL, mR};
            if (split == 0) vDSP_biquadm(sm3, ins, 1, outs, 1, 128);
            else if (split == 1) {
                vDSP_biquadm(sm2, ins, 1, mids, 1, 128);
                const float *m_in[2] = {mL, mR};
                vDSP_biquadm(sm1[2], m_in, 1, outs, 1, 128);
            } else {
                vDSP_biquadm(sm1[0], ins, 1, mids, 1, 128);
                const float *m1[2] = {mL, mR};
                vDSP_biquadm(sm1[1], m1, 1, outs, 1, 128);
                const float *m2[2] = {oL, oR};
                vDSP_biquadm(sm1[2], m2, 1, mids, 1, 128);
                memcpy(oL, mL, 128*4); memcpy(oR, mR, 128*4);
            }
            float e=0, bp=0;
            vDSP_svesq(x, 1, &e, 128); vDSP_svesq(oL, 1, &bp, 128);
            float rf = sqrtf((e+e)/256.0f), rb = sqrtf((bp+bp)/256.0f);
            float d_blk = (float)(20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6));
            float r = expf(-128.0f / 4800.0f);
            det_D = fmaf(1.0f - r, d_blk - det_D, det_D);
            float s_db = 0.5f * (det_D + 30.0f);
            if (s_db > 0.0f) s_db = 0.0f; if (s_db < -5.0f) s_db = -5.0f;
            float sf = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));
            if (b >= 11 && b <= 14) du20[b - 11] = (int)f2u(sf) - (int)tgt20[b - 11];
        }

        /* Now run full system_sounds! */
        vDSP_biquadm_ResetState(sm3); vDSP_biquadm_ResetState(sm2);
        for (int s = 0; s < 3; s++) vDSP_biquadm_ResetState(sm1[s]);
        float dD = 0.0f; size_t nd = 0;
        float bL[512], bR[512], wL[512], wR[512];
        for (size_t pos = 0; pos < n_frames; pos += 512) {
            size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
            const float *xL = inL + pos, *xR = inR + pos;
            const float *ins[2] = {xL, xR}; float *outs[2] = {oL, oR}; float *mids[2] = {mL, mR};
            if (split == 0) vDSP_biquadm(sm3, ins, 1, outs, 1, n);
            else if (split == 1) {
                vDSP_biquadm(sm2, ins, 1, mids, 1, n);
                const float *m_in[2] = {mL, mR};
                vDSP_biquadm(sm1[2], m_in, 1, outs, 1, n);
            } else {
                vDSP_biquadm(sm1[0], ins, 1, mids, 1, n);
                const float *m1[2] = {mL, mR};
                vDSP_biquadm(sm1[1], m1, 1, outs, 1, n);
                const float *m2[2] = {oL, oR};
                vDSP_biquadm(sm1[2], m2, 1, mids, 1, n);
                memcpy(oL, mL, n*4); memcpy(oR, mR, n*4);
            }
            float eL=0, eR=0, bLs=0, bRs=0;
            vDSP_svesq(xL, 1, &eL, n); vDSP_svesq(xR, 1, &eR, n);
            vDSP_svesq(oL, 1, &bLs, n); vDSP_svesq(oR, 1, &bRs, n);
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
        printf("  ord=%d split=%d: du20=[%+5d,%+5d,%+5d,%+5d] | sys_sounds nd=%zu/1226268\n",
               ord, split, du20[0], du20[1], du20[2], du20[3], nd);
        vDSP_biquadm_DestroySetup(sm3); vDSP_biquadm_DestroySetup(sm2);
        for (int s = 0; s < 3; s++) vDSP_biquadm_DestroySetup(sm1[s]);
    }
    return 0;
}
