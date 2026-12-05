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
    printf("%-28s: diffs=%7zu/%zu (%5.2f%%), max_ulp=%5u, max_abs=%.3e, SNR=%.2f dB\n",
           name, diffs, n, 100.0 * diffs / n, max_ulp, max_abs, snr);
}

int main(int argc, char **argv) {
    // Load 2ch input and 4ch LSM Poff output
    FILE *fi = fopen(argv[1], "rb");
    FILE *fr = fopen(argv[2], "rb");
    fseek(fi, 0, SEEK_END); size_t bi = ftell(fi); fseek(fi, 0, SEEK_SET);
    size_t nf = bi / (2 * sizeof(float));
    float *in2 = malloc(bi);
    fread(in2, 1, bi, fi); fclose(fi);

    float *ref4 = malloc(nf * 4 * sizeof(float));
    fread(ref4, sizeof(float), nf * 4, fr); fclose(fr);

    // Deinterleave ch0 (woofer L) and ch2 (tweeter L)
    float *x0 = calloc(nf, sizeof(float));
    float *r0 = calloc(nf, sizeof(float));
    float *r2 = calloc(nf, sizeof(float));
    for (size_t i = 0; i < nf; i++) {
        x0[i] = in2[i * 2 + 0];
        r0[i] = ref4[i * 4 + 0];
        r2[i] = ref4[i * 4 + 2];
    }

    // Check tweeter pure 352-sample delay first
    float *t_pred = calloc(nf, sizeof(float));
    for (size_t i = 352; i < nf; i++) t_pred[i] = x0[i - 352];
    report("Tweeter ch2 pure delay 352", r2, t_pred, nf);

    // Compute AID37 woofer bilinear TS biquad from exact preset params:
    // Let's take Rdc, Bl, Mms, Rms, Kms, f_des, Q_des, MaxDCBoost from argv[3..10]
    double Rdc = atof(argv[3]), Bl = atof(argv[4]), Mms = atof(argv[5]), Rms = atof(argv[6]), Kms = atof(argv[7]);
    double f_des = atof(argv[8]), Q_des = atof(argv[9]), max_boost = atof(argv[10]);
    double fs = 48000.0;

    double w0 = sqrt(Kms / Mms);
    double f0 = w0 / (2.0 * M_PI);
    double Q0 = sqrt(Kms * Mms) / (Rms + (Bl * Bl) / Rdc);
    double fp = fmax(f_des, f0 * pow(10.0, -max_boost / 40.0));
    double wp = 2.0 * M_PI * fp;
    double Qp = Q_des;

    double K = 2.0 * fs;
    double K2 = K * K;
    double B0 = K2 + (w0 / Q0) * K + w0 * w0;
    double B1 = 2.0 * (w0 * w0 - K2);
    double B2 = K2 - (w0 / Q0) * K + w0 * w0;
    double A0 = K2 + (wp / Qp) * K + wp * wp;
    double A1 = 2.0 * (wp * wp - K2);
    double A2 = K2 - (wp / Qp) * K + wp * wp;

    double b0 = B0 / A0, b1 = B1 / A0, b2 = B2 / A0, a1 = A1 / A0, a2 = A2 / A0;
    printf("Coeffs: b=[%.10f, %.10f, %.10f], a=[1, %.10f, %.10f]\n", b0, b1, b2, a1, a2);

    float *y = calloc(nf, sizeof(float));

    // 1. vDSP_biquad (f32)
    {
        double c[5] = {b0, b1, b2, a1, a2};
        vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(c, 1);
        float delay[4] = {0};
        vDSP_biquad(setup, delay, t_pred, 1, y, 1, nf);
        report("vDSP_biquad (f32)", r0, y, nf);
        vDSP_biquad_DestroySetup(setup);
    }
    // 2. vDSP_biquadD (f64)
    {
        double c[5] = {b0, b1, b2, a1, a2};
        vDSP_biquad_SetupD setup = vDSP_biquad_CreateSetupD(c, 1);
        double delay[4] = {0};
        double *xd = calloc(nf, sizeof(double)), *yd = calloc(nf, sizeof(double));
        for (size_t i = 0; i < nf; i++) xd[i] = (double)t_pred[i];
        vDSP_biquadD(setup, delay, xd, 1, yd, 1, nf);
        for (size_t i = 0; i < nf; i++) y[i] = (float)yd[i];
        report("vDSP_biquadD (f64)", r0, y, nf);
        vDSP_biquad_DestroySetupD(setup);
        free(xd); free(yd);
    }
    // 3. vDSP_deq22 (f32)
    {
        float c[5] = {(float)b0, (float)b1, (float)b2, (float)a1, (float)a2};
        float *xp = calloc(nf + 2, sizeof(float));
        float *yp = calloc(nf + 2, sizeof(float));
        memcpy(xp + 2, t_pred, nf * sizeof(float));
        vDSP_deq22(xp, 1, c, yp, 1, nf);
        report("vDSP_deq22 (f32)", r0, yp + 2, nf);
        free(xp); free(yp);
    }
    // 4. Scalar TDF-II f64
    {
        double z1 = 0, z2 = 0;
        for (size_t i = 0; i < nf; i++) {
            double x = (double)t_pred[i];
            double out = b0 * x + z1;
            z1 = b1 * x - a1 * out + z2;
            z2 = b2 * x - a2 * out;
            y[i] = (float)out;
        }
        report("Scalar TDF-II f64", r0, y, nf);
    }
    // 5. Scalar DF-I f64
    {
        double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        for (size_t i = 0; i < nf; i++) {
            double x = (double)t_pred[i];
            double out = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            x2 = x1; x1 = x; y2 = y1; y1 = out;
            y[i] = (float)out;
        }
        report("Scalar DF-I f64", r0, y, nf);
    }
    // 6. Scalar TDF-II f32
    {
        float fb0 = (float)b0, fb1 = (float)b1, fb2 = (float)b2, fa1 = (float)a1, fa2 = (float)a2;
        float z1 = 0, z2 = 0;
        for (size_t i = 0; i < nf; i++) {
            float x = t_pred[i];
            float out = fb0 * x + z1;
            z1 = fb1 * x - fa1 * out + z2;
            z2 = fb2 * x - fa2 * out;
            y[i] = out;
        }
        report("Scalar TDF-II f32", r0, y, nf);
    }
    // 7. Scalar DF-I f32
    {
        float fb0 = (float)b0, fb1 = (float)b1, fb2 = (float)b2, fa1 = (float)a1, fa2 = (float)a2;
        float x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        for (size_t i = 0; i < nf; i++) {
            float x = t_pred[i];
            float out = fb0 * x + fb1 * x1 + fb2 * x2 - fa1 * y1 - fa2 * y2;
            x2 = x1; x1 = x; y2 = y1; y1 = out;
            y[i] = out;
        }
        report("Scalar DF-I f32", r0, y, nf);
    }
    return 0;
}
