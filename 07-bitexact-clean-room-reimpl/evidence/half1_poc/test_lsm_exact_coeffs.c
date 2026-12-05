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
    printf("%-28s: diffs=%7zu/%zu (%5.2f%%), max_ulp=%7u, max_abs=%.3e, SNR=%.2f dB\n",
           name, diffs, n, 100.0 * diffs / n, max_ulp, max_abs, snr);
}

int main(void) {
    // First generate a unit impulse into universal_host -O LSM to extract EXACT h[0..5]
    FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/00_in.f32", "rb");
    FILE *fr = fopen("lsm_poff.f32", "rb");
    fseek(fi, 0, SEEK_END); size_t bi = ftell(fi); fseek(fi, 0, SEEK_SET);
    size_t nf = bi / (2 * sizeof(float));
    float *in2 = malloc(bi); fread(in2, 1, bi, fi); fclose(fi);
    float *ref4 = malloc(nf * 4 * sizeof(float)); fread(ref4, sizeof(float), nf * 4, fr); fclose(fr);
    float *x0 = calloc(nf, sizeof(float)), *r0 = calloc(nf, sizeof(float));
    for (size_t i = 352; i < nf; i++) x0[i] = in2[(i - 352) * 2 + 0];
    for (size_t i = 0; i < nf; i++) r0[i] = ref4[i * 4 + 0];

    // Check pre-warped bilinear vs float32-param bilinear vs Prony!
    double Rdc = 4.211227893829346, Bl = 0.7775164842605591, Mms = 0.0007559999823570251;
    double Rms = 0.8043289184570312, Kms = 8109.3486328125;
    double f_des = 300.0, Q_des = 1.399999976158142, max_boost = 1.2000000476837158;
    double fs = 48000.0;

    // Variant A: Prony from ANALYSIS.md
    double sets[3][5] = {
        {0.9906896353, -1.9513167996, 0.9651747643, -1.9516102906, 0.9555710819},
        // Variant B: Prewarped bilinear (matching w0 & wp via tan)
        {0},
        // Variant C: float32 math for w0/Q0/fp/bilinear
        {0}
    };
    // Compute Variant B: tan(pi*f/fs) warping for zero & pole
    {
        double w0 = sqrt(Kms / Mms);
        double f0 = w0 / (2.0 * M_PI);
        double Q0 = sqrt(Kms * Mms) / (Rms + (Bl * Bl) / Rdc);
        double fp = fmax(f_des, f0 * pow(10.0, -max_boost / 40.0));
        double Qp = Q_des;
        double kz = tan(M_PI * f0 / fs);
        double kp = tan(M_PI * fp / fs);
        // Normalize DC gain to (fp/f0)^2? No, in bilinear H(0) = (w0/wp)^2 = (f0/fp)^2 -> B(1)/A(1) = (kz/kp)^2 or (w0/wp)^2!
        // Standard prewarped s = (w0/kz)*(z-1)/(z+1): wait for numerator & denominator with different freqs:
        double c0 = (f0 / fp) * (f0 / fp);
        // s/w0 -> (1/kz)*(z-1)/(z+1), s/wp -> (1/kp)*(z-1)/(z+1)
        // H(z) = c0 * ((1/kz)^2 (z-1)^2 + (1/(Q0*kz))(z^2-1) + (z+1)^2) / ((1/kp)^2 (z-1)^2 + (1/(Qp*kp))(z^2-1) + (z+1)^2)
        double nz2 = 1.0/(kz*kz), nz1 = 1.0/(Q0*kz);
        double dp2 = 1.0/(kp*kp), dp1 = 1.0/(Qp*kp);
        double B0 = c0 * (nz2 + nz1 + 1.0), B1 = c0 * (2.0 - 2.0*nz2), B2 = c0 * (nz2 - nz1 + 1.0);
        double A0 = dp2 + dp1 + 1.0,        A1 = 2.0 - 2.0*dp2,        A2 = dp2 - dp1 + 1.0;
        sets[1][0] = B0/A0; sets[1][1] = B1/A0; sets[1][2] = B2/A0; sets[1][3] = A1/A0; sets[1][4] = A2/A0;
    }
    // Compute Variant C: pure float32 bilinear
    {
        float fRdc = (float)Rdc, fBl = (float)Bl, fMms = (float)Mms, fRms = (float)Rms, fKms = (float)Kms;
        float fw0 = sqrtf(fKms / fMms);
        float ff0 = fw0 / (float)(2.0 * M_PI);
        float fQ0 = sqrtf(fKms * fMms) / (fRms + (fBl * fBl) / fRdc);
        float ffp = fmaxf((float)f_des, ff0 * powf(10.0f, -(float)max_boost / 40.0f));
        float fwp = (float)(2.0 * M_PI) * ffp;
        float fQp = (float)Q_des;
        float K = 2.0f * (float)fs, K2 = K * K;
        float B0 = K2 + (fw0 / fQ0) * K + fw0 * fw0;
        float B1 = 2.0f * (fw0 * fw0 - K2);
        float B2 = K2 - (fw0 / fQ0) * K + fw0 * fw0;
        float A0 = K2 + (fwp / fQp) * K + fwp * fwp;
        float A1 = 2.0f * (fwp * fwp - K2);
        float A2 = K2 - (fwp / fQp) * K + fwp * fwp;
        sets[2][0] = B0/A0; sets[2][1] = B1/A0; sets[2][2] = B2/A0; sets[2][3] = A1/A0; sets[2][4] = A2/A0;
    }

    const char *snames[3] = {"Prony(ANALYSIS.md)", "Prewarped(tan)", "Float32-Bilinear"};
    float *y = calloc(nf, sizeof(float));
    for (int s = 0; s < 3; s++) {
        double b0 = sets[s][0], b1 = sets[s][1], b2 = sets[s][2], a1 = sets[s][3], a2 = sets[s][4];
        printf("\n=== %s: b=[%.10f, %.10f, %.10f] a=[1, %.10f, %.10f] ===\n", snames[s], b0, b1, b2, a1, a2);
        {
            vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(sets[s], 1);
            float delay[4] = {0};
            vDSP_biquad(setup, delay, x0, 1, y, 1, nf);
            report("  vDSP_biquad (f32)", r0, y, nf);
            vDSP_biquad_DestroySetup(setup);
        }
        {
            double z1 = 0, z2 = 0;
            for (size_t i = 0; i < nf; i++) {
                double x = (double)x0[i];
                double out = b0 * x + z1;
                z1 = b1 * x - a1 * out + z2;
                z2 = b2 * x - a2 * out;
                y[i] = (float)out;
            }
            report("  Scalar TDF-II f64", r0, y, nf);
        }
        {
            float fb0=b0, fb1=b1, fb2=b2, fa1=a1, fa2=a2, z1=0, z2=0;
            for (size_t i = 0; i < nf; i++) {
                float x = x0[i];
                float out = fb0 * x + z1;
                z1 = fb1 * x - fa1 * out + z2;
                z2 = fb2 * x - fa2 * out;
                y[i] = out;
            }
            report("  Scalar TDF-II f32", r0, y, nf);
        }
    }
    return 0;
}
