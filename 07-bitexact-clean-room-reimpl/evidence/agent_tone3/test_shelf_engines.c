#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int count_diffs(const float *a, const float *b) {
    int d = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua != ub) d++;
    }
    return d;
}

static void run_tdf2_f32(const float c[5], float out[512], int use_fma) {
    float z1 = 0, z2 = 0;
    for (int i = 0; i < 512; i++) {
        float x = (i == 0) ? 1.0f : 0.0f;
        float y;
        if (use_fma) {
            y  = fmaf(c[0], x, z1);
            z1 = fmaf(-c[3], y, fmaf(c[1], x, z2));
            z2 = fmaf(-c[4], y, c[2] * x);
        } else {
            y  = c[0]*x + z1;
            z1 = c[1]*x - c[3]*y + z2;
            z2 = c[2]*x - c[4]*y;
        }
        out[i] = y;
    }
}

static void run_df1_f32(const float c[5], float out[512]) {
    float x1=0, x2=0, y1=0, y2=0;
    for (int i = 0; i < 512; i++) {
        float x = (i == 0) ? 1.0f : 0.0f;
        float y = c[0]*x + c[1]*x1 + c[2]*x2 - c[3]*y1 - c[4]*y2;
        x2 = x1; x1 = x; y2 = y1; y1 = y;
        out[i] = y;
    }
}

static void run_df2_f32(const float c[5], float out[512]) {
    float w1=0, w2=0;
    for (int i = 0; i < 512; i++) {
        float x = (i == 0) ? 1.0f : 0.0f;
        float w = x - c[3]*w1 - c[4]*w2;
        float y = c[0]*w + c[1]*w1 + c[2]*w2;
        w2 = w1; w1 = w;
        out[i] = y;
    }
}

static void run_df1_f64(const double c[5], float out[512]) {
    double x1=0, x2=0, y1=0, y2=0;
    for (int i = 0; i < 512; i++) {
        double x = (i == 0) ? 1.0 : 0.0;
        double y = c[0]*x + c[1]*x1 + c[2]*x2 - c[3]*y1 - c[4]*y2;
        x2 = x1; x1 = x; y2 = y1; y1 = y;
        out[i] = (float)y;
    }
}

static void run_vdsp_biquad1(const double c[5], float out[512]) {
    vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(c, 1);
    float in[512]={0}, dly[4]={0};
    in[0] = 1.0f;
    vDSP_biquad(st, dly, in, 1, out, 1, 512);
    vDSP_biquad_DestroySetup(st);
}

static void run_vdsp_deq22(const float c[5], float out[512]) {
    float in[514]={0}, tmp[514]={0};
    in[2] = 1.0f;
    vDSP_deq22(in, 1, c, tmp, 1, 512);
    memcpy(out, tmp+2, 512*sizeof(float));
}

static void run_vdsp_bqm1(const double c[5], float out[512]) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[512]={0}; in[0] = 1.0f;
    const float *ins[1] = {in}; float *outs[1] = {out};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
}

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    char path[256];
    float ref[512], out[512];
    const double PId = 3.14159265358979323846;

    /* Test N2_6dB across ALL engines! */
    snprintf(path, sizeof(path), "%s/shelf_N2_6dB.f32", S);
    FILE *f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);

    double wc = tan(PId * sqrt(6000.0 * 3000.0) / 48000.0);
    double G = pow(10.0, 6.0 / 20.0), gp = pow(G, 0.25), c = sqrt(2.0);
    double wz = wc / gp, wp = wc * gp, dp = 1.0 + c*wp + wp*wp;
    double cd[5] = {
        G*(1.0 + c*wz + wz*wz)/dp, G*2.0*(wz*wz - 1.0)/dp, G*(1.0 - c*wz + wz*wz)/dp,
        2.0*(wp*wp - 1.0)/dp, (1.0 - c*wp + wp*wp)/dp
    };
    float cf[5] = {(float)cd[0], (float)cd[1], (float)cd[2], (float)cd[3], (float)cd[4]};

    printf("=== N2_6dB (exact double coeffs) ===\n");
    run_tdf2_f32(cf, out, 0); printf("  TDF2 f32 nofma:  %d/512\n", count_diffs(out, ref));
    run_tdf2_f32(cf, out, 1); printf("  TDF2 f32 fma:    %d/512\n", count_diffs(out, ref));
    run_df1_f32(cf, out);     printf("  DF1  f32:        %d/512\n", count_diffs(out, ref));
    run_df2_f32(cf, out);     printf("  DF2  f32:        %d/512\n", count_diffs(out, ref));
    run_df1_f64(cd, out);     printf("  DF1  f64:        %d/512\n", count_diffs(out, ref));
    run_vdsp_biquad1(cd, out);printf("  vDSP_biquad(1):  %d/512\n", count_diffs(out, ref));
    run_vdsp_deq22(cf, out);  printf("  vDSP_deq22:      %d/512\n", count_diffs(out, ref));
    run_vdsp_bqm1(cd, out);   printf("  vDSP_biquadm(1): %d/512\n", count_diffs(out, ref));

    /* Test N1_orig (Slot 7) across ALL engines! */
    snprintf(path, sizeof(path), "%s/shelf_N1_orig.f32", S);
    f = fopen(path, "rb"); fread(ref, 4, 512, f); fclose(f);
    double f0 = 1539.9212646484375, f1 = 1026.6142578125, g = 1.3668289184570312;
    wc = tan(PId * sqrt(f0 * f1) / 48000.0);
    G = pow(10.0, g / 20.0); double A = sqrt(G);
    dp = 1.0 + wc*A;
    double c1d[5] = {G*(1.0+wc/A)/dp, G*(wc/A-1.0)/dp, 0.0, (wc*A-1.0)/dp, 0.0};
    float c1f[5] = {(float)c1d[0], (float)c1d[1], 0.0f, (float)c1d[3], 0.0f};
    printf("\n=== N1_orig (Slot 7, 1-sec exact double coeffs) ===\n");
    run_tdf2_f32(c1f, out, 0); printf("  TDF2 f32 nofma:  %d/512\n", count_diffs(out, ref));
    run_tdf2_f32(c1f, out, 1); printf("  TDF2 f32 fma:    %d/512\n", count_diffs(out, ref));
    run_df1_f32(c1f, out);     printf("  DF1  f32:        %d/512\n", count_diffs(out, ref));
    run_df2_f32(c1f, out);     printf("  DF2  f32:        %d/512\n", count_diffs(out, ref));
    run_df1_f64(c1d, out);     printf("  DF1  f64:        %d/512\n", count_diffs(out, ref));
    run_vdsp_biquad1(c1d, out);printf("  vDSP_biquad(1):  %d/512\n", count_diffs(out, ref));
    run_vdsp_deq22(c1f, out);  printf("  vDSP_deq22:      %d/512\n", count_diffs(out, ref));
    run_vdsp_bqm1(c1d, out);   printf("  vDSP_biquadm(1): %d/512\n", count_diffs(out, ref));
    return 0;
}
