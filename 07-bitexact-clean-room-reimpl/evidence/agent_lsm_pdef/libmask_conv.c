
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <string.h>

/* Convolve x with 1024-tap tr, then 640-pt Hann DFT every 256 samples -> return gm, p25, p40, p50, trim_gm(75%), am */
void analyze_conv_640(
    const float *x, int n_samples, const float *tr1024, float tg,
    int k_lo, int k_hi,
    double *out_gm, double *out_p25, double *out_p40, double *out_p50, double *out_tgm, double *out_am,
    int n_chunks
) {
    /* Time-domain convolution y_pa[i] = tg * sum_{m=0}^{1023} tr[m] * x[i - m] */
    float *y = (float *)calloc((size_t)n_samples, sizeof(float));
    /* Reverse tr for vDSP_conv or direct dot */
    for (int i = 0; i < n_samples; i++) {
        int m_max = (i < 1023) ? i : 1023;
        double acc = 0.0;
        for (int m = 0; m <= m_max; m++) acc += (double)tr1024[m] * (double)x[i - m];
        y[i] = (float)(acc * (double)tg);
    }

    vDSP_DFT_Setup dft = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    float hann[640];
    double w_norm = 0.0;
    for (int i = 0; i < 640; i++) {
        hann[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / 640.0f));
        w_norm += (double)hann[i] * (double)hann[i];
    }
    const double p_ref2 = 4e-10;
    const double scale = 1.0 / (4.0 * 320.0 * w_norm * p_ref2);
    float in_re[320], in_im[320], out_re[320], out_im[320];
    double dbs[320];
    for (int c = 0; c < n_chunks; c++) {
        int end = (c + 1) * 256;
        for (int i = 0; i < 320; i++) {
            int i0 = end - 640 + 2*i;
            int i1 = i0 + 1;
            in_re[i] = (i0 >= 0 && i0 < n_samples) ? y[i0] * hann[2*i] : 0.0f;
            in_im[i] = (i1 >= 0 && i1 < n_samples) ? y[i1] * hann[2*i+1] : 0.0f;
        }
        vDSP_DFT_Execute(dft, in_re, in_im, out_re, out_im);
        double sum_db = 0.0, sum_p = 0.0;
        int cnt = 0;
        for (int k = k_lo; k <= k_hi; k++) {
            double re = out_re[k], im = out_im[k];
            double p = (re*re + im*im) * scale;
            double ldb = 10.0 * log10(p > 1e-18 ? p : 1e-18);
            dbs[cnt++] = ldb;
            sum_db += ldb;
            sum_p += p;
        }
        for (int a = 0; a < cnt; a++) {
            for (int b = a + 1; b < cnt; b++) {
                if (dbs[b] < dbs[a]) { double t = dbs[a]; dbs[a] = dbs[b]; dbs[b] = t; }
            }
        }
        /* Trimmed geometric mean of bottom 75% bins (rejects top 25% tonal spikes!) */
        int n75 = (cnt * 3) / 4;
        double sum75 = 0.0;
        for (int a = 0; a < n75; a++) sum75 += dbs[a];
        out_gm[c]  = sum_db / (double)cnt + 29.8;
        out_p25[c] = dbs[cnt / 4] + 29.8;
        out_p40[c] = dbs[(cnt * 2) / 5] + 29.8;
        out_p50[c] = dbs[cnt / 2] + 29.8;
        out_tgm[c] = sum75 / (double)n75 + 29.8;
        out_am[c]  = 10.0 * log10((sum_p / (double)cnt) > 1e-18 ? (sum_p / (double)cnt) : 1e-18) + 29.8;
    }
    vDSP_DFT_DestroySetup(dft);
    free(y);
}
