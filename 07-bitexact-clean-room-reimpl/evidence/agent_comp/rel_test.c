
#include "proto_comp2.c"

void run_wire_rel_mode(int band_idx, double thresh, double ratio, double gr, double mk_db, double rt_ms,
                       int rel_mode, const float *in2, float *out2, size_t n) {
    BandDyn bd;
    band_init(&bd, band_idx, thresh, ratio, gr, mk_db, rt_ms, 1.0, 0, 0, 0, 0, 1, 48000.0);
    double tau = (rt_ms * 0.001 * 48000.0) / (double)bd.stride;
    float beta_exp = (float)(-expm1(-1.0 / tau));
    float beta_inv = (float)(1.0 / tau);
    float beta_inv1 = (float)(1.0 / (tau + 1.0));
    double k_bilin = tan(M_PI / (2.0 * M_PI * tau)); /* tan(1/(2*tau)) */
    float b0_r = (float)(k_bilin / (1.0 + k_bilin));
    float a1_r = (float)((k_bilin - 1.0) / (1.0 + k_bilin));
    float a_exp = (float)exp(-1.0 / tau);
    double d_g_rel = 1.0;
    double d_a = exp(-1.0 / tau);
    float z_rel = 0.0f;

    const int s = bd.stride;
    const int H = bd.hold_dec;
    for (size_t i = 0; i < n; i++) {
        float xL = in2[2*i], xR = in2[2*i+1];
        int sub = (int)(i % (size_t)s);
        if (sub == 0) {
            float pk = fmaxf(fabsf(xL), fabsf(xR));
            bd.pk_ring[bd.ring_pos] = pk;
            bd.ring_pos = (bd.ring_pos + 1 == H) ? 0 : bd.ring_pos + 1;
            float mpk = 0.0f;
            for (int j = 0; j < H; j++) if (bd.pk_ring[j] > mpk) mpk = bd.pk_ring[j];
            float gt = eval_bspline(bd.knots, mpk);
            bd.g_rel_prev = bd.g_rel;
            if (gt < bd.g_rel) {
                bd.g_rel = gt;
                d_g_rel = gt;
                z_rel = gt * (1.0f - b0_r);
            } else {
                if (rel_mode == 0) {
                    bd.g_rel = a_exp * bd.g_rel + (1.0f - a_exp) * gt;
                } else if (rel_mode == 1) {
                    bd.g_rel = bd.g_rel + beta_exp * (gt - bd.g_rel);
                } else if (rel_mode == 2) {
                    bd.g_rel = fmaf(beta_exp, gt - bd.g_rel, bd.g_rel);
                } else if (rel_mode == 3) {
                    bd.g_rel = fmaf(a_exp, bd.g_rel, beta_exp * gt);
                } else if (rel_mode == 4) {
                    bd.g_rel = bd.g_rel + beta_inv * (gt - bd.g_rel);
                } else if (rel_mode == 5) {
                    bd.g_rel = bd.g_rel + beta_inv1 * (gt - bd.g_rel);
                } else if (rel_mode == 6) {
                    d_g_rel = d_a * d_g_rel + (1.0 - d_a) * (double)gt;
                    bd.g_rel = (float)d_g_rel;
                } else if (rel_mode == 7) {
                    float y = fmaf(b0_r, gt, z_rel);
                    z_rel = fmaf(-a1_r, y, b0_r * gt);
                    bd.g_rel = y;
                } else if (rel_mode == 8) {
                    /* Release in log domain? g = exp(a*log(g) + (1-a)*log(gt)) */
                    bd.g_rel = expf(a_exp * logf(bd.g_rel) + beta_exp * logf(gt));
                }
            }
        }
        float frac = (float)(sub + 1) / (float)s;
        float g_in = bd.g_rel_prev + frac * (bd.g_rel - bd.g_rel_prev);
        bd.fir_hist[bd.fir_pos] = g_in;
        float gf = 0.0f;
        int idx = bd.fir_pos;
        for (int k = 0; k < 48; k++) {
            gf += bd.w48[k] * bd.fir_hist[idx];
            idx = (idx == 0) ? 47 : (idx - 1);
        }
        bd.fir_pos = (bd.fir_pos + 1 == 48) ? 0 : bd.fir_pos + 1;
        float gs = fmaf(bd.b0_50, gf, bd.z50);
        bd.z50 = fmaf(-bd.a1_50, gs, bd.b0_50 * gf);
        float g_out = (gf < gs && gs > 1e-20f) ? (gf + (gf/gs)*(gf/gs)*(gs - gf)) : gs;
        out2[2*i] = xL * g_out;
        out2[2*i+1] = xR * g_out;
    }
    free(bd.pk_ring);
}
