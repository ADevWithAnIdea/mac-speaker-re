
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

void run_os1(int mode, const double *u25, const float *in, float *out, size_t n, size_t bs, float sf, float inv_sf) {
    float h49[49]; double h49d[49];
    for (int i = 0; i < 49; i++) { h49d[i] = u25[abs(i - 24)]; h49[i] = (float)h49d[i]; }
    /* Polyphase even (25 taps: h49[0,2,4,...,48]) and odd (24 taps: h49[1,3,5,...,47]) */
    float he[25], ho[24];
    for (int i = 0; i < 25; i++) he[i] = h49[2*i];
    for (int i = 0; i < 24; i++) ho[i] = h49[2*i + 1];

    float up_h[48] = {0}, dn_h[48] = {0};
    double up_hd[48] = {0}, dn_hd[48] = {0};
    float *os_in = (float*)malloc((2*bs + 48)*sizeof(float));
    float *os_mid = (float*)malloc((2*bs + 48)*sizeof(float));
    float *os_out = (float*)malloc((2*bs)*sizeof(float));
    double *os_ind = (double*)malloc((2*bs + 48)*sizeof(double));
    double *os_midd = (double*)malloc((2*bs + 48)*sizeof(double));
    double *os_outd = (double*)malloc((2*bs)*sizeof(double));

    float pe_h[24] = {0}, po_h[23] = {0};
    float de_h[24] = {0}, do_h[23] = {0};
    float *pad_e = (float*)malloc((bs + 24)*sizeof(float));
    float *pad_o = (float*)malloc((bs + 23)*sizeof(float));
    float *ye = (float*)malloc(bs*sizeof(float));
    float *yo = (float*)malloc(bs*sizeof(float));
    float *ye2 = (float*)malloc(bs*sizeof(float));
    float *yo2 = (float*)malloc(bs*sizeof(float));

    size_t sc = 0;
    for (size_t pos = 0; pos < n; pos += bs) {
        size_t m = (pos + bs <= n) ? bs : (n - pos);
        if (mode == 0) { // current 49-tap vDSP_conv (-1)
            memcpy(os_in, up_h, 48*sizeof(float));
            for (size_t i = 0; i < m; i++) { os_in[48 + 2*i] = 2.0f * (in[pos+i] * sf); os_in[48 + 2*i + 1] = 0.0f; }
            memcpy(up_h, os_in + 2*m, 48*sizeof(float));
            memcpy(os_mid, dn_h, 48*sizeof(float));
            vDSP_conv(os_in, 1, h49 + 48, -1, os_mid + 48, 1, 2*m, 49);
            memcpy(dn_h, os_mid + 2*m, 48*sizeof(float));
            vDSP_conv(os_mid, 1, h49 + 48, -1, os_out, 1, 2*m, 49);
            for (size_t i = 0; i < m; i++) out[pos+i] = (sc + i < 24) ? 0.0f : (os_out[2*i] * inv_sf);
        } else if (mode == 1) { // 49-tap vDSP_convD (double!)
            memcpy(os_ind, up_hd, 48*sizeof(double));
            for (size_t i = 0; i < m; i++) { os_ind[48 + 2*i] = 2.0 * (double)(in[pos+i] * sf); os_ind[48 + 2*i + 1] = 0.0; }
            memcpy(up_hd, os_ind + 2*m, 48*sizeof(double));
            memcpy(os_midd, dn_hd, 48*sizeof(double));
            vDSP_convD(os_ind, 1, h49d + 48, -1, os_midd + 48, 1, 2*m, 49);
            for (size_t i = 0; i < 2*m; i++) os_midd[48 + i] = (double)(float)os_midd[48 + i];
            memcpy(dn_hd, os_midd + 2*m, 48*sizeof(double));
            vDSP_convD(os_midd, 1, h49d + 48, -1, os_outd, 1, 2*m, 49);
            for (size_t i = 0; i < m; i++) out[pos+i] = (sc + i < 24) ? 0.0f : ((float)os_outd[2*i] * inv_sf);
        } else if (mode == 2) { // polyphase 25/24-tap vDSP_conv!
            // Upsample: y[2i] = sum_{k=0..24} 2*he[k]*x[i-k], y[2i+1] = sum_{k=0..23} 2*ho[k]*x[i-k]
            memcpy(pad_e, pe_h, 24*sizeof(float));
            memcpy(pad_o, po_h, 23*sizeof(float));
            for (size_t i = 0; i < m; i++) { float x = 2.0f * (in[pos+i] * sf); pad_e[24+i] = x; pad_o[23+i] = x; }
            memcpy(pe_h, pad_e + m, 24*sizeof(float));
            memcpy(po_h, pad_o + m, 23*sizeof(float));
            vDSP_conv(pad_e, 1, he + 24, -1, ye, 1, m, 25);
            vDSP_conv(pad_o, 1, ho + 23, -1, yo, 1, m, 24);
            // Downsample: out[i] = sum_{k=0..24} he[k]*ye[i-k] + sum_{k=0..23} ho[k]*yo[i-1-k]
            memcpy(pad_e, de_h, 24*sizeof(float));
            memcpy(pad_e + 24, ye, m*sizeof(float));
            memcpy(de_h, pad_e + m, 24*sizeof(float));
            vDSP_conv(pad_e, 1, he + 24, -1, ye2, 1, m, 25);
            // For odd branch in downsampler: y_odd[i-1-k] needs 1-sample delay!
            float tmp_last = do_h[22];
            // Wait: simpler: shift yo by 1 sample into pad_o[23..23+m-1] using a 24-elem history?
            // Actually pad_o length m+23: pad_o[0..22] = do_h[0..22], pad_o[23..23+m-1] = yo[0..m-1], then conv starting at pad_o[0] aligns ho[0] with yo[i-1] if do_h has 24 elems!
            // Let's use 49-tap for downsample? No, do exact 24-elem history!
            // Skip mode 2 if history off by 1; check exact indexing:
            // os_mid[48+2i] = ye[i], os_mid[48+2i+1] = yo[i]
            // out[i] = sum_{j=0..48} h49[j] * os_mid[48+2i-j]
            //   even j=2k (k=0..24): h49[2k]*os_mid[48+2(i-k)] = he[k]*ye[i-k]
            //   odd  j=2k+1 (k=0..23): h49[2k+1]*os_mid[48+2(i-k-1)+1] = ho[k]*yo[i-1-k]
            (void)tmp_last;
            memcpy(pad_o, do_h, 23*sizeof(float));
            // Wait we need yo[i-24..i-1], which is 24 samples before yo[i], i.e. pad_e (size m+24)!
            // Reuse os_in as pad_o24!
            memcpy(os_in, up_h, 24*sizeof(float));
            memcpy(os_in + 24, yo, m*sizeof(float));
            memcpy(up_h, os_in + m, 24*sizeof(float));
            vDSP_conv(os_in, 1, ho + 23, -1, yo2, 1, m, 24);
            for (size_t i = 0; i < m; i++) out[pos+i] = (sc + i < 24) ? 0.0f : ((ye2[i] + yo2[i]) * inv_sf);
        } else if (mode == 3) { // 49-tap vDSP_conv (+1 forward stride, symmetric h49!)
            memcpy(os_in, up_h, 48*sizeof(float));
            for (size_t i = 0; i < m; i++) { os_in[48 + 2*i] = 2.0f * (in[pos+i] * sf); os_in[48 + 2*i + 1] = 0.0f; }
            memcpy(up_h, os_in + 2*m, 48*sizeof(float));
            memcpy(os_mid, dn_h, 48*sizeof(float));
            vDSP_conv(os_in, 1, h49, 1, os_mid + 48, 1, 2*m, 49);
            memcpy(dn_h, os_mid + 2*m, 48*sizeof(float));
            vDSP_conv(os_mid, 1, h49, 1, os_out, 1, 2*m, 49);
            for (size_t i = 0; i < m; i++) out[pos+i] = (sc + i < 24) ? 0.0f : (os_out[2*i] * inv_sf);
        }
        sc += m;
    }
    free(os_in); free(os_mid); free(os_out); free(os_ind); free(os_midd); free(os_outd);
    free(pad_e); free(pad_o); free(ye); free(yo); free(ye2); free(yo2);
}
