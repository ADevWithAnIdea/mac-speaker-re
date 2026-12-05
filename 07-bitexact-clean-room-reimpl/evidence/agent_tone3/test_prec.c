
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>

static void run_bqm(const double *coeffs, size_t n_sec, float *out, size_t n) {
    // 4ch same coeffs
    double *c4 = (double *)malloc(n_sec * 4 * 5 * sizeof(double));
    for (size_t s = 0; s < n_sec; s++) {
        for (int ch = 0; ch < 4; ch++) {
            for (int j = 0; j < 5; j++) c4[(s*4 + ch)*5 + j] = coeffs[s*5 + j];
        }
    }
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)n_sec, 4);
    float *in0 = (float *)calloc(n, sizeof(float));
    float *o0 = (float *)calloc(n, sizeof(float));
    float *o1 = (float *)calloc(n, sizeof(float));
    float *o2 = (float *)calloc(n, sizeof(float));
    float *o3 = (float *)calloc(n, sizeof(float));
    in0[0] = 1.0f;
    const float *ins[4] = { in0, in0, in0, in0 };
    float *outs[4] = { o0, o1, o2, o3 };
    vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)n);
    for (size_t i = 0; i < n; i++) out[i] = o0[i];
    free(in0); free(o0); free(o1); free(o2); free(o3); free(c4);
    vDSP_biquadm_DestroySetup(setup);
}

static int count_diffs(const float *a, const float *b, size_t n) {
    int d = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua != ub) d++;
    }
    return d;
}

// Test Butter1/2/4 LPF variants!
void test_butter_variants(float fc, float fs, int order, const float *ref, size_t n) {
    float out[512];
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;

    // Variant 0: f64 K = tan(pi*fc/fs), f64 coeffs
    {
        double K = tan(PId * (double)fc / (double)fs);
        double K2 = K * K;
        double c[10]; int ns = 0;
        if (order == 1) {
            c[0] = K/(1+K); c[1] = K/(1+K); c[2] = 0; c[3] = (K-1)/(1+K); c[4] = 0; ns = 1;
        } else {
            for (int k = 0; k < order/2; k++) {
                double d = 2.0 * sin(PId * (2*k+1) / (2.0*order));
                double a0 = 1.0 + d*K + K2;
                c[ns*5+0] = K2/a0; c[ns*5+1] = 2*K2/a0; c[ns*5+2] = K2/a0;
                c[ns*5+3] = 2*(K2-1)/a0; c[ns*5+4] = (1-d*K+K2)/a0; ns++;
            }
        }
        run_bqm(c, ns, out, n);
        printf("  V0 f64 tan/K            : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // Variant 1: f32 K = tanf(PIf * fc / fs), f32 math
    {
        float K = tanf(PIf * fc / fs);
        float K2 = K * K;
        double c[10]; int ns = 0;
        if (order == 1) {
            float a0 = 1.0f + K;
            c[0] = K/a0; c[1] = K/a0; c[2] = 0; c[3] = (K-1.0f)/a0; c[4] = 0; ns = 1;
        } else {
            for (int k = 0; k < order/2; k++) {
                float d = 2.0f * sinf(PIf * (2*k+1) / (2.0f*order));
                float a0 = 1.0f + d*K + K2;
                c[ns*5+0] = K2/a0; c[ns*5+1] = 2.0f*K2/a0; c[ns*5+2] = K2/a0;
                c[ns*5+3] = 2.0f*(K2-1.0f)/a0; c[ns*5+4] = (1.0f-d*K+K2)/a0; ns++;
            }
        }
        run_bqm(c, ns, out, n);
        printf("  V1 f32 tanf/K           : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // Variant 2: f32 C = 1/tanf(PIf * fc / fs)
    {
        float C = 1.0f / tanf(PIf * fc / fs);
        float C2 = C * C;
        double c[10]; int ns = 0;
        if (order == 1) {
            float a0 = 1.0f + C;
            c[0] = 1.0f/a0; c[1] = 1.0f/a0; c[2] = 0; c[3] = (1.0f-C)/a0; c[4] = 0; ns = 1;
        } else {
            for (int k = 0; k < order/2; k++) {
                float d = 2.0f * sinf(PIf * (2*k+1) / (2.0f*order));
                float a0 = 1.0f + d*C + C2;
                c[ns*5+0] = 1.0f/a0; c[ns*5+1] = 2.0f/a0; c[ns*5+2] = 1.0f/a0;
                c[ns*5+3] = 2.0f*(1.0f-C2)/a0; c[ns*5+4] = (1.0f-d*C+C2)/a0; ns++;
            }
        }
        run_bqm(c, ns, out, n);
        printf("  V2 f32 cotf=1/tanf      : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // Variant 3: f32 w = 2*PIf*fc/fs, RBJ cosf/sinf
    {
        float w = 2.0f * PIf * fc / fs;
        float cw = cosf(w), sw = sinf(w);
        double c[10]; int ns = 0;
        if (order >= 2) {
            for (int k = 0; k < order/2; k++) {
                float alpha = sw * sinf(PIf * (2*k+1) / (2.0f*order));
                float a0 = 1.0f + alpha;
                float b0 = 0.5f * (1.0f - cw) / a0;
                c[ns*5+0] = b0; c[ns*5+1] = (1.0f - cw)/a0; c[ns*5+2] = b0;
                c[ns*5+3] = (-2.0f * cw)/a0; c[ns*5+4] = (1.0f - alpha)/a0; ns++;
            }
            run_bqm(c, ns, out, n);
            printf("  V3 f32 RBJ cosf/sinf    : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
        }
    }
    // Variant 4: f32 tanf(PIf * fc / fs), wait: what about analog poles s_k -> bilinear in f32 or f64 with K = 2*fs*tanf(PIf*fc/fs) (standard textbook bilinear: 2*fs)!!
    {
        float wc = 2.0f * fs * tanf(PIf * fc / fs);
        float two_fs = 2.0f * fs;
        float tfs2 = two_fs * two_fs;
        float wc2 = wc * wc;
        double c[10]; int ns = 0;
        if (order == 1) {
            float a0 = two_fs + wc;
            c[0] = wc/a0; c[1] = wc/a0; c[2] = 0; c[3] = (wc - two_fs)/a0; c[4] = 0; ns = 1;
        } else {
            for (int k = 0; k < order/2; k++) {
                float d = 2.0f * sinf(PIf * (2*k+1) / (2.0f*order));
                float a0 = tfs2 + d*wc*two_fs + wc2;
                c[ns*5+0] = wc2/a0; c[ns*5+1] = 2.0f*wc2/a0; c[ns*5+2] = wc2/a0;
                c[ns*5+3] = 2.0f*(wc2 - tfs2)/a0; c[ns*5+4] = (tfs2 - d*wc*two_fs + wc2)/a0; ns++;
            }
        }
        run_bqm(c, ns, out, n);
        printf("  V4 f32 2*fs*tanf        : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // Variant 5: f64 K = tan(PIf*fc/fs) (only argument f32) + f64 coeffs
    {
        float arg = PIf * fc / fs;
        double K = tan((double)arg);
        double K2 = K * K;
        double c[10]; int ns = 0;
        if (order == 1) {
            c[0] = K/(1+K); c[1] = K/(1+K); c[2] = 0; c[3] = (K-1)/(1+K); c[4] = 0; ns = 1;
        } else {
            for (int k = 0; k < order/2; k++) {
                double d = 2.0 * sin(PId * (2*k+1) / (2.0*order));
                double a0 = 1.0 + d*K + K2;
                c[ns*5+0] = K2/a0; c[ns*5+1] = 2*K2/a0; c[ns*5+2] = K2/a0;
                c[ns*5+3] = 2*(K2-1)/a0; c[ns*5+4] = (1-d*K+K2)/a0; ns++;
            }
        }
        run_bqm(c, ns, out, n);
        printf("  V5 f64 tan((double)f32) : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // Variant 6: f32 tanf(w/2) with w = 2*PIf*fc/fs, and b0 = (1+a1+a2)/4!
    {
        float K = tanf(PIf * fc / fs);
        float K2 = K * K;
        double c[10]; int ns = 0;
        if (order >= 2) {
            for (int k = 0; k < order/2; k++) {
                float d = 2.0f * sinf(PIf * (2*k+1) / (2.0f*order));
                float a0 = 1.0f + d*K + K2;
                float a1 = 2.0f*(K2-1.0f)/a0;
                float a2 = (1.0f-d*K+K2)/a0;
                float b0 = (1.0f + a1 + a2) * 0.25f;
                c[ns*5+0] = b0; c[ns*5+1] = 2.0f*b0; c[ns*5+2] = b0;
                c[ns*5+3] = a1; c[ns*5+4] = a2; ns++;
            }
            run_bqm(c, ns, out, n);
            printf("  V6 f32 K->a1,a2,b0=sum/4: diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
        }
    }
    // Variant 7: f32 K = tanf(PIf * fc / fs), NO FMA? Wait: what about 2*sin vs 2*cos(pi*(order+2k+1)/(2*order))?
    // Variant 8: Standard analog s-plane bilinear from (b0_a, b1_a, b2_a, a0_a, a1_a, a2_a) in f32!
    // Suppose analog H(s) = 1 / (s^2/wc^2 + d*s/wc + 1) or wc^2 / (s^2 + d*wc*s + wc^2),
    // and bilinear transform maps (B0,B1,B2,A0,A1,A2) using T=1/fs -> K = 2*fs!
    // Wait: what if Tone3 uses f32 K = 1/tanf(PIf*fc/fs) OR f32 sinf(w0) / (1 + cosf(w0))?
    {
        float w = 2.0f * PIf * fc / fs;
        float K = sinf(w) / (1.0f + cosf(w));
        float K2 = K * K;
        double c[10]; int ns = 0;
        if (order >= 2) {
            for (int k = 0; k < order/2; k++) {
                float d = 2.0f * sinf(PIf * (2*k+1) / (2.0f*order));
                float a0 = 1.0f + d*K + K2;
                c[ns*5+0] = K2/a0; c[ns*5+1] = 2.0f*K2/a0; c[ns*5+2] = K2/a0;
                c[ns*5+3] = 2.0f*(K2-1.0f)/a0; c[ns*5+4] = (1.0f-d*K+K2)/a0; ns++;
            }
            run_bqm(c, ns, out, n);
            printf("  V7 f32 sin/(1+cos)      : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
        }
    }
    // Variant 8: what about vDSP_biquadm_SetTargetsFloat vs CreateSetup(double)? No, CreateSetup casts double->float!
    // Wait: what if Tone3 computes K in f64 with prewarp = 2*fs*tan(pi*fc/fs) AND casts to f32?!
    // Wait: in V0, f64 tan/K gave b0=0x39fba2bf vs ref=0x39fba2d0 (17 ULP LOW!).
    // Why is ref HIGHER than exact K?! What makes K SLIGHTLY BIGGER by +4.45e-8?!
    // WAIT A SECOND! Check w0 = 2*pi*fc/fs -> K_approx?! No!
    // Check fc = 2495.068603515625 -> tan(pi*fc/fs) = 0.164769128859.
    // What is (1 - cos(w)) / sin(w) in float32?!
    {
        float w = 2.0f * PIf * fc / fs;
        float K = (1.0f - cosf(w)) / sinf(w);
        float K2 = K * K;
        double c[10]; int ns = 0;
        if (order >= 2) {
            for (int k = 0; k < order/2; k++) {
                float d = 2.0f * sinf(PIf * (2*k+1) / (2.0f*order));
                float a0 = 1.0f + d*K + K2;
                c[ns*5+0] = K2/a0; c[ns*5+1] = 2.0f*K2/a0; c[ns*5+2] = K2/a0;
                c[ns*5+3] = 2.0f*(K2-1.0f)/a0; c[ns*5+4] = (1.0f-d*K+K2)/a0; ns++;
            }
            run_bqm(c, ns, out, n);
            printf("  V8 f32 (1-cos)/sin      : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
        }
    }
}

void test_slot7_variants(float g, float f0, float f1, float fs, const float *ref, size_t n) {
    float out[512];
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;

    // V0: f64
    {
        double fc = sqrt((double)f0 * (double)f1);
        double K = tan(PId * fc / fs);
        double sG = sqrt(pow(10.0, (double)g / 20.0));
        double wp = K * sG, wz = K / sG;
        double a0 = 1.0 + wp;
        double sc = wp / wz;
        double c[5] = { sc*(1+wz)/a0, sc*(wz-1)/a0, 0, (wp-1)/a0, 0 };
        run_bqm(c, 1, out, n);
        printf("  S7 V0 f64              : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // V1: f32 tanf + powf
    {
        float fc = sqrtf(f0 * f1);
        float K = tanf(PIf * fc / fs);
        float sG = powf(10.0f, g / 40.0f);
        float wp = K * sG, wz = K / sG;
        float a0 = 1.0f + wp;
        float sc = wp / wz;
        double c[5] = { sc*(1.0f+wz)/a0, sc*(wz-1.0f)/a0, 0, (wp-1.0f)/a0, 0 };
        run_bqm(c, 1, out, n);
        printf("  S7 V1 f32 wp/wz        : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // V2: f32 (K + sG)/(K + 1/sG)
    {
        float fc = sqrtf(f0 * f1);
        float K = tanf(PIf * fc / fs);
        float sG = powf(10.0f, g / 40.0f);
        float inv_sG = 1.0f / sG;
        float a0 = K + inv_sG;
        double c[5] = { (K+sG)/a0, (K-sG)/a0, 0, (K-inv_sG)/a0, 0 };
        run_bqm(c, 1, out, n);
        printf("  S7 V2 f32 (K+sG)/(K+1/sG): diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // V3: f32 with G = powf(10, g/20), wz = wc/sqrtf(G), wp = wc*sqrtf(G), wc = 2*fs*tanf(...)
    {
        float fc = sqrtf(f0 * f1);
        float wc = 2.0f * fs * tanf(PIf * fc / fs);
        float sG = sqrtf(powf(10.0f, g / 20.0f));
        float wp = wc * sG, wz = wc / sG;
        float tfs = 2.0f * fs;
        float a0 = tfs + wp;
        float sc = wp / wz;
        double c[5] = { sc*(tfs+wz)/a0, sc*(wz-tfs)/a0, 0, (wp-tfs)/a0, 0 };
        run_bqm(c, 1, out, n);
        printf("  S7 V3 f32 2*fs*tanf    : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // V4: f32 1st-order matched-Z? No, we checked bilinear vs matchedZ earlier!
    // Wait: what about f32 K = tanf(PIf * fc / fs) with C = 1/K?
    {
        float fc = sqrtf(f0 * f1);
        float C = 1.0f / tanf(PIf * fc / fs);
        float sG = powf(10.0f, g / 40.0f);
        float a0 = 1.0f + C / sG;
        double c[5] = { (1.0f + C*sG)/a0, (1.0f - C*sG)/a0, 0, (1.0f - C/sG)/a0, 0 };
        run_bqm(c, 1, out, n);
        printf("  S7 V4 f32 C=1/tanf     : diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
    // V5: f32 with wp = tanf(PIf*fc/fs * sG)? No, check!
    {
        float fc = sqrtf(f0 * f1);
        float sG = powf(10.0f, g / 40.0f);
        float wp = tanf(PIf * fc * sG / fs);
        float wz = tanf(PIf * fc / sG / fs);
        float a0 = 1.0f + wp;
        float sc = wp / wz;
        double c[5] = { sc*(1.0f+wz)/a0, sc*(wz-1.0f)/a0, 0, (wp-1.0f)/a0, 0 };
        run_bqm(c, 1, out, n);
        printf("  S7 V5 prewarp wp,wz sep: diffs=%d, b0_ref=%08x b0_out=%08x\n", count_diffs(ref, out, n), *(uint32_t*)&ref[0], *(uint32_t*)&out[0]);
    }
}
