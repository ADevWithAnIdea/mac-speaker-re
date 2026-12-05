#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* Test filter design variants for 7k Butter4 HPF + 13k Butter2 LPF:
 * 0: bilinear double -> double
 * 1: bilinear double -> float32
 * 2: bilinear float32 (tanf)
 * 3: RBJ double -> float32
 * 4: RBJ float32 (sinf/cosf)
 * 5: RBJ double -> double
 */
static void make_sec(int dmode, double fc, double sr, double q, int hp, double out[5]) {
    if (dmode == 0 || dmode == 1) {
        double K = tan(M_PI * fc / sr);
        double norm = 1.0 / (1.0 + K / q + K * K);
        double b0 = (hp ? 1.0 : K * K) * norm;
        double b1 = (hp ? -2.0 : 2.0) * b0;
        double a1 = 2.0 * (K * K - 1.0) * norm;
        double a2 = (1.0 - K / q + K * K) * norm;
        if (dmode == 1) { b0=(float)b0; b1=(float)b1; a1=(float)a1; a2=(float)a2; }
        out[0]=b0; out[1]=b1; out[2]=b0; out[3]=a1; out[4]=a2;
    } else if (dmode == 2) {
        float K = tanf((float)M_PI * (float)fc / (float)sr);
        float qf = (float)q;
        float norm = 1.0f / (1.0f + K / qf + K * K);
        float b0 = (hp ? 1.0f : K * K) * norm;
        float b1 = (hp ? -2.0f : 2.0f) * b0;
        float a1 = 2.0f * (K * K - 1.0f) * norm;
        float a2 = (1.0f - K / qf + K * K) * norm;
        out[0]=b0; out[1]=b1; out[2]=b0; out[3]=a1; out[4]=a2;
    } else if (dmode == 3 || dmode == 5) {
        double w0 = 2.0 * M_PI * fc / sr;
        double cw = cos(w0), sw = sin(w0), alpha = sw / (2.0 * q);
        double a0 = 1.0 + alpha;
        double b0 = (hp ? (1.0 + cw) * 0.5 : (1.0 - cw) * 0.5) / a0;
        double b1 = (hp ? -(1.0 + cw) : (1.0 - cw)) / a0;
        double a1 = (-2.0 * cw) / a0;
        double a2 = (1.0 - alpha) / a0;
        if (dmode == 3) { b0=(float)b0; b1=(float)b1; a1=(float)a1; a2=(float)a2; }
        out[0]=b0; out[1]=b1; out[2]=b0; out[3]=a1; out[4]=a2;
    } else {
        float w0 = 2.0f * (float)M_PI * (float)fc / (float)sr;
        float cw = cosf(w0), sw = sinf(w0), alpha = sw / (2.0f * (float)q);
        float a0 = 1.0f + alpha;
        float b0 = (hp ? (1.0f + cw) * 0.5f : (1.0f - cw) * 0.5f) / a0;
        float b1 = (hp ? -(1.0f + cw) : (1.0f - cw)) / a0;
        float a1 = (-2.0f * cw) / a0;
        float a2 = (1.0f - alpha) / a0;
        out[0]=b0; out[1]=b1; out[2]=b0; out[3]=a1; out[4]=a2;
    }
}

/* Compute exact magnitude ratio in dB at f_hz relative to dmode=0 */
static double mag_db(const double c15[15], double f_hz) {
    double w = 2.0 * M_PI * f_hz / 48000.0;
    double cr = cos(w), ci = -sin(w);
    double c2r = cos(2*w), c2i = -sin(2*w);
    double tot = 1.0;
    for (int s = 0; s < 3; s++) {
        double b0=c15[5*s], b1=c15[5*s+1], b2=c15[5*s+2], a1=c15[5*s+3], a2=c15[5*s+4];
        double nr = b0 + b1*cr + b2*c2r, ni = b1*ci + b2*c2i;
        double dr = 1.0 + a1*cr + a2*c2r, di = a1*ci + a2*c2i;
        tot *= sqrt((nr*nr + ni*ni) / (dr*dr + di*di));
    }
    return 20.0 * log10(tot);
}

static void read_f32(const char *path, float **out, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    *out = malloc((size_t)sz); fread(*out, 1, (size_t)sz, f); fclose(f);
    *n_out = (size_t)sz / 4;
}

typedef struct { float b0,b1,b2,a1,a2,z1,z2; } SBqF;
static void sbq_tdf2_fma(SBqF *b, const float *x, float *y, size_t n) {
    float b0=b->b0,b1=b->b1,b2=b->b2,a1=b->a1,a2=b->a2,z1=b->z1,z2=b->z2;
    for (size_t i = 0; i < n; i++) {
        float xi = x[i];
        float o = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, o, fmaf(b1, xi, z2));
        z2 = fmaf(b2, xi, -a2 * o);
        y[i] = o;
    }
    b->z1=z1; b->z2=z2;
}

int main(void) {
    double q0 = 1.0 / (2.0 * cos(M_PI * 1.0 / 8.0));
    double q1 = 1.0 / (2.0 * cos(M_PI * 3.0 / 8.0));
    double ql = 1.0 / sqrt(2.0);
    double ref0[15];
    make_sec(0, 7000, 48000, q0, 1, ref0);
    make_sec(0, 7000, 48000, q1, 1, ref0 + 5);
    make_sec(0, 13000, 48000, ql, 0, ref0 + 10);
    double m7_0 = mag_db(ref0, 7000.0), m10_0 = mag_db(ref0, 10000.0);

    printf("Oracle targets: dH(7k) = -4.12e-6 dB, dH(10k) = +1.37e-6 dB\n");
    const char *dnames[] = {"bilin_d", "bilin_d->f", "bilin_f", "rbj_d->f", "rbj_f", "rbj_d"};
    for (int dm = 0; dm < 6; dm++) {
        double c15[15];
        make_sec(dm, 7000, 48000, q0, 1, c15);
        make_sec(dm, 7000, 48000, q1, 1, c15 + 5);
        make_sec(dm, 13000, 48000, ql, 0, c15 + 10);
        printf("  %-10s: dH(7k)=%+.3e dB  dH(10k)=%+.3e dB  dH(13k)=%+.3e dB\n",
               dnames[dm], mag_db(c15, 7000)-m7_0, mag_db(c15, 10000)-m10_0, mag_db(c15, 13000)-mag_db(ref0, 13000));
    }

    /* Also test ALL dmodes with vDSP_biquad (f32) and vDSP_biquadD and TDF2fma on system_sounds! */
    float *tone3, *ref_hf;
    size_t nt, nr;
    read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &tone3, &nt);
    read_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &ref_hf, &nr);
    size_t n_frames = nt / 4;
    float *inL = malloc(n_frames * 4), *inR = malloc(n_frames * 4);
    for (size_t i = 0; i < n_frames; i++) { inL[i] = tone3[4*i+2]; inR[i] = tone3[4*i+3]; }

    float sat_poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float sat_clamp = u2f(0x403dc28f);

    printf("\n=== Full system_sounds HF sat_only os=0 de=0 ===\n");
    for (int dm = 0; dm < 6; dm++) {
        double c15[15];
        make_sec(dm, 7000, 48000, q0, 1, c15);
        make_sec(dm, 7000, 48000, q1, 1, c15 + 5);
        make_sec(dm, 13000, 48000, ql, 0, c15 + 10);
        for (int impl = 0; impl < 3; impl++) {
            vDSP_biquad_Setup sf3 = vDSP_biquad_CreateSetup(c15, 3);
            vDSP_biquad_SetupD sd3 = vDSP_biquad_CreateSetupD(c15, 3);
            float delf[2][8] = {{0}}; double deld[2][8] = {{0}};
            SBqF sbq[2][3];
            for (int c = 0; c < 2; c++) for (int s = 0; s < 3; s++)
                sbq[c][s] = (SBqF){(float)c15[5*s],(float)c15[5*s+1],(float)c15[5*s+2],(float)c15[5*s+3],(float)c15[5*s+4],0,0};
            float dD = 0.0f; size_t nd = 0;
            float tA[512], tB[512], bL[512], bR[512], wL[512], wR[512];
            double din[512], dout[512];
            for (size_t pos = 0; pos < n_frames; pos += 512) {
                size_t n = (n_frames - pos < 512) ? (n_frames - pos) : 512;
                const float *xL = inL + pos, *xR = inR + pos;
                float eL=0, eR=0, bLs=0, bRs=0;
                vDSP_svesq(xL, 1, &eL, n); vDSP_svesq(xR, 1, &eR, n);
                for (int c = 0; c < 2; c++) {
                    const float *xc = c ? xR : xL;
                    if (impl == 0) vDSP_biquad(sf3, delf[c], xc, 1, tA, 1, n);
                    else if (impl == 1) {
                        for (size_t i = 0; i < n; i++) din[i] = xc[i];
                        vDSP_biquadD(sd3, deld[c], din, 1, dout, 1, n);
                        for (size_t i = 0; i < n; i++) tA[i] = (float)dout[i];
                    } else {
                        sbq_tdf2_fma(&sbq[c][0], xc, tA, n);
                        sbq_tdf2_fma(&sbq[c][1], tA, tB, n);
                        sbq_tdf2_fma(&sbq[c][2], tB, tA, n);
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
            printf("  %-10s impl=%s: nd=%zu\n", dnames[dm], impl==0?"vDSP_f32":impl==1?"vDSP_f64":"TDF2_fma", nd);
            vDSP_biquad_DestroySetup(sf3); vDSP_biquad_DestroySetupD(sd3);
        }
    }
    return 0;
}
