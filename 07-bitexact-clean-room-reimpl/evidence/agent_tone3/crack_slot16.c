#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}

static void eval_4ch(const double *secs, int nsec, const float *ref, int *diffs, double *snr, float *maxabs) {
    double c4[16 * 20];
    for (int s = 0; s < nsec; s++)
        for (int ch = 0; ch < 4; ch++) {
            int base = s*20 + ch*5;
            if (ch == 0) for (int j=0;j<5;j++) c4[base+j] = secs[s*5+j];
            else { c4[base]=1.0; for (int j=1;j<5;j++) c4[base+j]=0.0; }
        }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)nsec, 4);
    float in0[512]={0}, in1[512]={0}, out0[512], out1[512]; in0[0]=1.0f;
    const float *ins[4]={in0,in1,in1,in1}; float *outs[4]={out0,out1,out1,out1};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
    int d = 0; double ss=0, sd=0; float ma=0;
    for (int i=0;i<512;i++) {
        if (ulpd(out0[i], ref[i])) d++;
        float e = fabsf(out0[i] - ref[i]); if (e > ma) ma = e;
        ss += (double)ref[i]*ref[i]; sd += (double)(out0[i]-ref[i])*(out0[i]-ref[i]);
    }
    *diffs = d; *snr = sd > 0 ? 10.0*log10(ss/sd) : 999.0; *maxabs = ma;
}

static void design_shelf_var(float f_a, float f_b, float g_db, int mode, int rev_pairs, int rem_first,
                             double *dst, int *cnt) {
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;
    int is_hs = (f_a > f_b);
    double f_hi = is_hs ? f_a : f_b, f_lo = is_hs ? f_b : f_a;
    double N, wc, G;
    if (mode & 1) {
        /* float32 N, wc, G */
        float ratio = (float)f_hi / (float)f_lo;
        N = (double)(fabsf(g_db) / (3.0f * log2f(ratio)));
        wc = (double)tanf(PIf * sqrtf((float)f_lo * (float)f_hi) / 48000.0f);
        G = (double)powf(10.0f, 0.05f * g_db);
    } else {
        double pi_ = (mode & 2) ? (double)PIf : PId;
        N = fabs((double)g_db) / (3.0 * log2(f_hi / f_lo));
        wc = tan(pi_ * sqrt(f_lo * f_hi) / 48000.0);
        G = (mode & 4) ? (double)powf(10.0f, 0.05f * g_db) : pow(10.0, (double)g_db / 20.0);
    }
    int M_lo = (int)floor(N), M_hi = (int)ceil(N);
    double frac = N - M_lo;
    int n_pairs = M_hi / 2;
    double rem = N - 2.0 * n_pairs;

    /* Helper for remainder */
    double rsec[5]; int has_rem = (fabs(rem) > 1e-12);
    if (has_rem) {
        double g_r = pow(G, rem / (2.0 * N));
        double wz = is_hs ? wc/g_r : wc*g_r;
        double wp = is_hs ? wc*g_r : wc/g_r;
        double sc = is_hs ? pow(G, rem / N) : 1.0;
        double dp = 1.0 + wp;
        rsec[0] = sc*(1.0+wz)/dp; rsec[1] = sc*(wz-1.0)/dp; rsec[2] = 0; rsec[3] = (wp-1.0)/dp; rsec[4] = 0;
    }

    if (rem_first && has_rem) {
        for (int j=0;j<5;j++) dst[(*cnt)*5 + j] = rsec[j];
        (*cnt)++;
    }
    for (int idx = 0; idx < n_pairs; idx++) {
        int k = rev_pairs ? (n_pairs - 1 - idx) : idx;
        double th_lo = (M_lo > 0) ? (PId * (M_lo - 2*k - 1) / (2.0 * M_lo)) : 0.0;
        if (th_lo < 0) th_lo = 0;
        double th_hi = PId * (M_hi - 2*k - 1) / (2.0 * M_hi);
        if (th_hi < 0) th_hi = 0;
        double th = th_lo + frac * (th_hi - th_lo);
        double c = 2.0 * cos(th);
        double g_p = pow(G, 1.0 / (2.0 * N));
        double wz = is_hs ? wc/g_p : wc*g_p;
        double wp = is_hs ? wc*g_p : wc/g_p;
        double sc = is_hs ? pow(G, 2.0 / N) : 1.0;
        double dp = 1.0 + c*wp + wp*wp;
        double *o = dst + (*cnt)*5;
        if (mode & 8) {
            /* float32 coefficients computation! */
            float cf = (float)c, wzf = (float)wz, wpf = (float)wp, scf = (float)sc;
            float dpf = 1.0f + cf*wpf + wpf*wpf;
            o[0] = scf*(1.0f + cf*wzf + wzf*wzf)/dpf;
            o[1] = scf*2.0f*(wzf*wzf - 1.0f)/dpf;
            o[2] = scf*(1.0f - cf*wzf + wzf*wzf)/dpf;
            o[3] = 2.0f*(wpf*wpf - 1.0f)/dpf;
            o[4] = (1.0f - cf*wpf + wpf*wpf)/dpf;
        } else {
            o[0] = sc*(1.0 + c*wz + wz*wz)/dp;
            o[1] = sc*2.0*(wz*wz - 1.0)/dp;
            o[2] = sc*(1.0 - c*wz + wz*wz)/dp;
            o[3] = 2.0*(wp*wp - 1.0)/dp;
            o[4] = (1.0 - c*wp + wp*wp)/dp;
        }
        (*cnt)++;
    }
    if (!rem_first && has_rem) {
        for (int j=0;j<5;j++) dst[(*cnt)*5 + j] = rsec[j];
        (*cnt)++;
    }
}

int main(void) {
    float ref[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/t3_slot16_ref.f32", "rb");
    fread(ref, 4, 512, f); fclose(f);
    for (int i=0;i<512;i++) ref[i] = -ref[i]; /* ch0 phase flip */

    /* Slot 16 exact params: g=+1.580572, f0=744.293823, f1=818.723022, f2=1842.1272, f3=2053.50537 */
    float g = 1.5805720090866089f;
    float f0 = 744.2938232421875f, f1 = 818.7230224609375f;
    float f2 = 1842.127197265625f, f3 = 2053.50537109375f;

    /* Test LowShelf+HighShelf vs HighShelf+HighShelf vs LowShelf+LowShelf, and edge order! */
    for (int edge_type = 0; edge_type < 4; edge_type++)
    for (int mode = 0; mode < 16; mode++)
    for (int rev = 0; rev < 2; rev++)
    for (int rf = 0; rf < 2; rf++) {
        double secs[60]; int cnt = 0;
        if (edge_type == 0) {
            /* HS(+g, f1, f0) + HS(-g, f3, f2) [current] */
            design_shelf_var(f1, f0,  g, mode, rev, rf, secs, &cnt);
            design_shelf_var(f3, f2, -g, mode, rev, rf, secs, &cnt);
        } else if (edge_type == 1) {
            /* HS(-g, f3, f2) + HS(+g, f1, f0) [reversed edge order!] */
            design_shelf_var(f3, f2, -g, mode, rev, rf, secs, &cnt);
            design_shelf_var(f1, f0,  g, mode, rev, rf, secs, &cnt);
        } else if (edge_type == 2) {
            /* LS(-g, f0, f1) + LS(+g, f2, f3) [both LowShelf!] */
            design_shelf_var(f0, f1, -g, mode, rev, rf, secs, &cnt);
            design_shelf_var(f2, f3,  g, mode, rev, rf, secs, &cnt);
        } else {
            /* LS(+g, f2, f3) + LS(-g, f0, f1) */
            design_shelf_var(f2, f3,  g, mode, rev, rf, secs, &cnt);
            design_shelf_var(f0, f1, -g, mode, rev, rf, secs, &cnt);
        }
        int diffs; double snr; float ma;
        eval_4ch(secs, cnt, ref, &diffs, &snr, &ma);
        if (snr > 125.0 || diffs < 400) {
            printf("et=%d m=%2d rev=%d rf=%d (nsec=%d): diffs=%3d/512 snr=%6.2f dB max=%.3e\n",
                   edge_type, mode, rev, rf, cnt, diffs, snr, ma);
        }
    }
    return 0;
}
