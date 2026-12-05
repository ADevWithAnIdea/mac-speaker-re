#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static void report(const char *name, const float *ref, const float *pred, size_t n) {
    size_t diffs = 0; uint32_t max_ulp = 0; double max_abs = 0.0;
    double ss = 0.0, sd = 0.0;
    for (size_t i = 0; i < n; i++) {
        uint32_t a = bits(ref[i]), b = bits(pred[i]);
        ss += (double)ref[i] * (double)ref[i];
        if (a != b) {
            diffs++;
            double d = fabs((double)ref[i] - (double)pred[i]);
            if (d > max_abs) max_abs = d;
            sd += d * d;
            if ((a >> 31) == (b >> 31)) {
                uint32_t u = a > b ? a - b : b - a;
                if (u > max_ulp) max_ulp = u;
            }
        }
    }
    double snr = 10.0 * log10((ss + 1e-30) / (sd + 1e-30));
    printf("%-34s: diffs=%7zu/%zu (%5.2f%%), max_ulp=%6u, max_abs=%.3e, SNR=%.2f dB\n",
           name, diffs, n, 100.0 * diffs / n, max_ulp, max_abs, snr);
}

int main(void) {
    FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/00_in.f32", "rb");
    FILE *fr = fopen("lsm_poff.f32", "rb");
    fseek(fi, 0, SEEK_END); size_t bi = ftell(fi); fseek(fi, 0, SEEK_SET);
    size_t nf = bi / (2 * sizeof(float));
    float *in2 = malloc(bi); fread(in2, 1, bi, fi); fclose(fi);
    float *ref4 = malloc(nf * 4 * sizeof(float)); fread(ref4, sizeof(float), nf * 4, fr); fclose(fr);
    float *x0 = calloc(nf, sizeof(float)), *r0 = calloc(nf, sizeof(float));
    for (size_t i = 352; i < nf; i++) x0[i] = in2[(i - 352) * 2 + 0];
    for (size_t i = 0; i < nf; i++) r0[i] = ref4[i * 4 + 0];

    double Rdc = 4.211227893829346, Bl = 0.7775164842605591, Mms = 0.0007559999823570251;
    double Rms = 0.8043289184570312, Kms = 8109.3486328125;
    double f_des = 300.0, Q_des = 1.399999976158142, max_boost = 1.2000000476837158, fs = 48000.0;
    double w0 = sqrt(Kms / Mms), f0 = w0 / (2.0 * M_PI);
    double Q0 = sqrt(Kms * Mms) / (Rms + (Bl * Bl) / Rdc);
    double fp = fmax(f_des, f0 * pow(10.0, -max_boost / 40.0));
    double wp = 2.0 * M_PI * fp, Qp = Q_des;
    double K = 2.0 * fs, K2 = K * K;
    double B0 = K2 + (w0 / Q0) * K + w0 * w0, B1 = 2.0 * (w0 * w0 - K2), B2 = K2 - (w0 / Q0) * K + w0 * w0;
    double A0 = K2 + (wp / Qp) * K + wp * wp, A1 = 2.0 * (wp * wp - K2), A2 = K2 - (wp / Qp) * K + wp * wp;

    // Quantize coeffs to float32, then promote back to double!
    double cb[5] = { (double)(float)(B0/A0), (double)(float)(B1/A0), (double)(float)(B2/A0),
                     (double)(float)(A1/A0), (double)(float)(A2/A0) };
    printf("f32-quantized coeffs: %.12f, %.12f, %.12f, %.12f, %.12f\n", cb[0], cb[1], cb[2], cb[3], cb[4]);
    float *y = calloc(nf, sizeof(float));

    // 1. vDSP_biquad with f32-quantized coeffs (chunked by 512)
    {
        vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(cb, 1);
        float delay[4] = {0};
        for (size_t p = 0; p < nf; p += 512) {
            size_t n = (nf - p < 512) ? (nf - p) : 512;
            vDSP_biquad(s, delay, x0 + p, 1, y + p, 1, n);
        }
        report("vDSP_biquad(f32-coeffs)", r0, y, nf);
        vDSP_biquad_DestroySetup(s);
    }
    // 2. vDSP_biquadD with f32-quantized coeffs
    {
        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(cb, 1);
        double delay[4] = {0};
        double *xd = calloc(nf, sizeof(double)), *yd = calloc(nf, sizeof(double));
        for (size_t i = 0; i < nf; i++) xd[i] = (double)x0[i];
        vDSP_biquadD(s, delay, xd, 1, yd, 1, nf);
        for (size_t i = 0; i < nf; i++) y[i] = (float)yd[i];
        report("vDSP_biquadD(f32-coeffs)", r0, y, nf);
        vDSP_biquad_DestroySetupD(s);
        free(xd); free(yd);
    }
    // 3. TDF-II f64 state, f32-quantized coeffs
    {
        double z1=0, z2=0;
        for (size_t i = 0; i < nf; i++) {
            double x = (double)x0[i];
            double out = cb[0]*x + z1;
            z1 = cb[1]*x - cb[3]*out + z2;
            z2 = cb[2]*x - cb[4]*out;
            y[i] = (float)out;
        }
        report("TDF-II f64 state, f32-coeffs", r0, y, nf);
    }
    // 4. DF-II f64 state, f32-quantized coeffs
    {
        double w1=0, w2=0;
        for (size_t i = 0; i < nf; i++) {
            double w = (double)x0[i] - cb[3]*w1 - cb[4]*w2;
            double out = cb[0]*w + cb[1]*w1 + cb[2]*w2;
            w2 = w1; w1 = w;
            y[i] = (float)out;
        }
        report("DF-II  f64 state, f32-coeffs", r0, y, nf);
    }
    // 5. DF-I f64 state, f32-quantized coeffs
    {
        double x1=0, x2=0, y1=0, y2=0;
        for (size_t i = 0; i < nf; i++) {
            double x = (double)x0[i];
            double out = cb[0]*x + cb[1]*x1 + cb[2]*x2 - cb[3]*y1 - cb[4]*y2;
            x2=x1; x1=x; y2=y1; y1=out;
            y[i] = (float)out;
        }
        report("DF-I   f64 state, f32-coeffs", r0, y, nf);
    }
    // 6. DF-II f32 state, f32-quantized coeffs
    {
        float b0=cb[0], b1=cb[1], b2=cb[2], a1=cb[3], a2=cb[4], w1=0, w2=0;
        for (size_t i = 0; i < nf; i++) {
            float w = x0[i] - a1*w1 - a2*w2;
            float out = b0*w + b1*w1 + b2*w2;
            w2 = w1; w1 = w;
            y[i] = out;
        }
        report("DF-II  f32 state, f32-coeffs", r0, y, nf);
    }
    return 0;
}
