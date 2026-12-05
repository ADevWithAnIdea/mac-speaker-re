
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
void analyze_640(const float *x, int n_samples, const float *h2_321, float tg,
                 int k_lo, int k_hi, double *out_gm, double *out_am, double *out_med, int n_chunks) {
    vDSP_DFT_Setup dft = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    float hann[640];
    double w_norm = 0.0;
    for (int i = 0; i < 640; i++) {
        hann[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / 640.0f));
        w_norm += (double)hann[i] * (double)hann[i];
    }
    const double p_ref2 = 4e-10; /* (20e-6)^2 */
    /* vDSP_DFT_zrop outputs 2x standard DFT on real bins -> |X_vdsp|^2 = 4 * |X_std|^2 */
    const double scale = ((double)tg * (double)tg) / (4.0 * 320.0 * w_norm * p_ref2);
    float in_re[320], in_im[320], out_re[320], out_im[320];
    double dbs[320];
    for (int c = 0; c < n_chunks; c++) {
        int end = (c + 1) * 256;
        for (int i = 0; i < 320; i++) {
            int i0 = end - 640 + 2*i;
            int i1 = i0 + 1;
            float s0 = (i0 >= 0 && i0 < n_samples) ? x[i0] * hann[2*i] : 0.0f;
            float s1 = (i1 >= 0 && i1 < n_samples) ? x[i1] * hann[2*i+1] : 0.0f;
            in_re[i] = s0;
            in_im[i] = s1;
        }
        vDSP_DFT_Execute(dft, in_re, in_im, out_re, out_im);
        double sum_db = 0.0, sum_p = 0.0;
        int cnt = 0;
        for (int k = k_lo; k <= k_hi; k++) {
            double re = out_re[k], im = out_im[k];
            double p = (re*re + im*im) * scale * (double)h2_321[k];
            double ldb = 10.0 * log10(p > 1e-18 ? p : 1e-18);
            dbs[cnt++] = ldb;
            sum_db += ldb;
            sum_p += p;
        }
        /* sort dbs for median */
        for (int a = 0; a < cnt; a++) {
            for (int b = a + 1; b < cnt; b++) {
                if (dbs[b] < dbs[a]) { double t = dbs[a]; dbs[a] = dbs[b]; dbs[b] = t; }
            }
        }
        out_gm[c] = sum_db / (double)cnt + 29.8;
        out_am[c] = 10.0 * log10((sum_p / (double)cnt) > 1e-18 ? (sum_p / (double)cnt) : 1e-18) + 29.8;
        out_med[c] = dbs[cnt / 2] + 29.8;
    }
    vDSP_DFT_DestroySetup(dft);
}
