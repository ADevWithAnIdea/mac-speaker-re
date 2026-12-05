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
static int test_4ch(const double *secs, int nsec, const float *ref) {
    double c4[16 * 20];
    for (int s = 0; s < nsec; s++)
        for (int ch = 0; ch < 4; ch++) {
            int base = s*20 + ch*5;
            if (ch == 2) for (int j=0;j<5;j++) c4[base+j] = secs[s*5+j];
            else { c4[base]=1.0; for (int j=1;j<5;j++) c4[base+j]=0.0; }
        }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)nsec, 4);
    float in0[512]={0}, in2[512]={0}, out0[512], out2[512]; in2[0]=1.0f;
    const float *ins[4]={in0,in0,in2,in0}; float *outs[4]={out0,out0,out2,out0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
    int d = 0; for (int i=0;i<512;i++) if (ulpd(out2[i], ref[i])) d++;
    return d;
}

typedef struct { const char *nm; const char *file; float g, f0, f1; float ref[512]; } N1Case;

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    N1Case C[5] = {
        {"N1_orig", "shelf32k_N1_orig.f32", 1.3668289184570312f, 1539.9212646484375f, 1026.6142578125f},
        {"N1_6dB",  "shelf_N1_6dB.f32",     6.0f, 4000.0f, 1000.0f},
        {"N1_3dB",  "shelf_N1_3dB.f32",     3.0f, 6000.0f, 3000.0f},
        {"N1_cut",  "shelf_N1_cut.f32",    -6.0f, 4000.0f, 1000.0f},
        {"N1_LS",   "shelf32k_N1_LS.f32",   6.0f, 1000.0f, 4000.0f},
    };
    for (int i=0;i<5;i++) {
        char p[256]; snprintf(p, sizeof(p), "%s/%s", S, C[i].file);
        FILE *f = fopen(p, "rb"); fread(C[i].ref, 4, 512, f); fclose(f);
    }

    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;

    /* WAIT A SECOND!
     * Why did N1_6dB have pole p2 = (1-wc)/(1+wc) AND N1_orig have pole p2 = (1-wc)/(1+wc)?
     * Think: HOW do you build a 1st-order shelf from TWO 1st-order sections with poles at wp and wc?!
     * Look at the 2 halves:
     *   Half A (pole @ wp, zero @ wc):  (s + wc) / (s + wp)   [or scaled by A, or scaled by G, or DC=1, or Nyq=1]
     *   Half B (pole @ wc, zero @ wz):  (s + wz) / (s + wc)   [or scaled by A, or scaled by G, or DC=1, or Nyq=1]
     * Wait: WHAT ABOUT:
     *   In design_cont_shelf for N = 1.0:
     *     If N = 1.0 goes through the GENERAL loop (M_lo = 1, M_hi = 1, n_pairs = 0, rem = 1): that's ONLY 1 section!
     *     WHY did Tone3 emit TWO sections for N = 1.0?!
     *     WAIT A SECOND!! WHAT IF N = 1.0 USES:
     *       sec0 = 1st-order shelf with half the gain (G_half = sqrt(G), i.e. g/2 dB)?!
     *       NO!! If you cascade two identical N=1 shelves of g/2 dB, the pole would be at wc * G^(1/4), NOT wc * G^(1/2)!!
     *       Here the TWO poles are EXPLICITLY at wp = wc * G^(1/2) AND wc!!
     *     WAIT A SECOND!! WHAT IF IT'S:
     *       sec0 = (1/H_LP1(wp)) * H_LP1(wc)? No, (s+wc)/(s+wp) IS a lead-lag (shelving!) section of HALF the gain (from wc to wp = sqrt(G)),
     *       and (s+wz)/(s+wc) IS a lead-lag section of the OTHER HALF of the gain (from wz to wc = sqrt(G))!!
     *     YES!! LOOK AT THAT:
     *       HighShelf(fc, G) = LeadLag(f_zero=fc, f_pole=fc*sqrt(G)) * LeadLag(f_zero=fc/sqrt(G), f_pole=fc)!!
     *       WAIT A SECOND!! WHAT ABOUT A **NORMAL** 1st-order Lead-Lag:
     *         H1(s) = (1 + s/wc) / (1 + s/wp)  [DC = 1, Nyq = wp/wc = sqrt(G) = A!]
     *         H2(s) = (1 + s/wz) / (1 + s/wc)  [DC = 1, Nyq = wc/wz = sqrt(G) = A!]
     *       CHECK BILINEAR OF H1 AND H2!!
     *         H1(z): (1 + (1-z^-1)/(wc*(1+z^-1))) / (1 + (1-z^-1)/(wp*(1+z^-1)))
     *              = (wc*(1+z^-1) + (1-z^-1)) / (wp*(1+z^-1) + (1-z^-1)) * (wp/wc)
     *              = A * ((1+wc) + (wc-1)*z^-1) / ((1+wp) + (wp-1)*z^-1)
     *         WAIT: Notice (1 + 1/wc) = (1 + cot_c), and (1 + 1/wp) = (1 + cot_p)!!
     *         H1(z) = ((1 + cot_c) + (1 - cot_c)*z^-1) / ((1 + cot_p) + (1 - cot_p)*z^-1) !!
     *         H2(z) = ((1 + cot_z) + (1 - cot_z)*z^-1) / ((1 + cot_c) + (1 - cot_c)*z^-1) !!
     *     OH!! MY!! GOD!!
     *     TEST H1(z) AND H2(z) IN BOTH ORDERS, IN f32 AND f64, WITH tan/cot, AND WITH DIFFERENT GAIN SPLITS!!
     */
    for (int fmode = 0; fmode < 8; fmode++) {
        for (int gsplit = 0; gsplit < 4; gsplit++) {
            for (int rev = 0; rev < 2; rev++) {
                int tot = 0, ds[5];
                for (int i = 0; i < 5; i++) {
                    int is_hs = C[i].f0 > C[i].f1;
                    float f_hi = is_hs ? C[i].f0 : C[i].f1;
                    float f_lo = is_hs ? C[i].f1 : C[i].f0;
                    double fc = (fmode & 1) ? (double)sqrtf(f_lo * f_hi) : sqrt((double)f_lo * (double)f_hi);
                    double pi_ = (fmode & 2) ? (double)PIf : PId;
                    double wc = tan(pi_ * fc / 48000.0);
                    double G = (fmode & 4) ? (double)powf(10.0f, C[i].g / 20.0f) : pow(10.0, (double)C[i].g / 20.0);
                    double A = (fmode & 4) ? (double)sqrtf((float)G) : sqrt(G);

                    /* Also test if w_p = tan(pi * fc * A / fs) vs wc * A !! */
                    double wp = is_hs ? (wc * A) : (wc / A);
                    double wz = is_hs ? (wc / A) : (wc * A);

                    /* secA: pole @ wp, zero @ wc; secB: pole @ wc, zero @ wz */
                    double gA = 1.0, gB = 1.0;
                    if (is_hs) {
                        if (gsplit == 0) { gA = A; gB = A; }       /* DC=1 each! */
                        else if (gsplit == 1) { gA = 1.0; gB = G; } /* all G on secB */
                        else if (gsplit == 2) { gA = G; gB = 1.0; } /* all G on secA */
                        else { gA = A; gB = A; } /* wait: test cot form in f32! */
                    } else {
                        if (gsplit == 0) { gA = 1.0; gB = 1.0; }   /* Nyq=1 each: (1+wc)/(1+wp) has Nyq=1! */
                        else if (gsplit == 1) { gA = 1.0/A; gB = A; }
                        else if (gsplit == 2) { gA = A; gB = 1.0/A; }
                        else { gA = 1.0; gB = 1.0; }
                    }
                    double sA[5], sB[5];
                    if (gsplit == 3) {
                        /* f32 cotangent form! */
                        float cc = (float)(1.0 / wc), cp = (float)(1.0 / wp), cz = (float)(1.0 / wz);
                        if (is_hs) {
                            float dA = 1.0f + cp, dB = 1.0f + cc;
                            sA[0] = (1.0f + cc)/dA; sA[1] = (1.0f - cc)/dA; sA[2] = 0; sA[3] = (1.0f - cp)/dA; sA[4] = 0;
                            sB[0] = (1.0f + cz)/dB; sB[1] = (1.0f - cz)/dB; sB[2] = 0; sB[3] = (1.0f - cc)/dB; sB[4] = 0;
                        } else {
                            float dA = 1.0f + (float)wp, dB = 1.0f + (float)wc;
                            sA[0] = (1.0f + (float)wc)/dA; sA[1] = ((float)wc - 1.0f)/dA; sA[2] = 0; sA[3] = ((float)wp - 1.0f)/dA; sA[4] = 0;
                            sB[0] = (1.0f + (float)wz)/dB; sB[1] = ((float)wz - 1.0f)/dB; sB[2] = 0; sB[3] = ((float)wc - 1.0f)/dB; sB[4] = 0;
                        }
                    } else {
                        double dA = 1.0 + wp, dB = 1.0 + wc;
                        sA[0] = gA*(1.0 + wc)/dA; sA[1] = gA*(wc - 1.0)/dA; sA[2] = 0; sA[3] = (wp - 1.0)/dA; sA[4] = 0;
                        sB[0] = gB*(1.0 + wz)/dB; sB[1] = gB*(wz - 1.0)/dB; sB[2] = 0; sB[3] = (wc - 1.0)/dB; sB[4] = 0;
                    }
                    double s2[10];
                    if (!rev) { memcpy(s2, sA, 40); memcpy(s2+5, sB, 40); }
                    else      { memcpy(s2, sB, 40); memcpy(s2+5, sA, 40); }
                    ds[i] = test_4ch(s2, 2, C[i].ref);
                    tot += ds[i];
                }
                if (tot < 1500)
                    printf("fm=%d gs=%d rev=%d -> tot=%4d [%3d, %3d, %3d, %3d, %3d]\n",
                           fmode, gsplit, rev, tot, ds[0], ds[1], ds[2], ds[3], ds[4]);
            }
        }
    }

    /* WAIT A SECOND!! ALSO TEST wp = tan(pi * fc * A / fs) vs wc * A !!
     * What if Apple prewarps f_p = fc * sqrt(G) and f_z = fc / sqrt(G) SEPARATELY?! */
    printf("\n--- Testing separate prewarp tan(pi*fc*A/fs) vs wc*A ---\n");
    for (int i = 0; i < 5; i++) {
        int is_hs = C[i].f0 > C[i].f1;
        double f_hi = is_hs ? C[i].f0 : C[i].f1, f_lo = is_hs ? C[i].f1 : C[i].f0;
        double fc = sqrt(f_lo * f_hi);
        double G = pow(10.0, (double)C[i].g / 20.0), A = sqrt(G);
        double wc = tan(PId * fc / 48000.0);
        double wp1 = is_hs ? wc*A : wc/A;
        double wp2 = is_hs ? tan(PId * fc * A / 48000.0) : tan(PId * fc / A / 48000.0);
        double p_ora = (double)C[i].ref[2] / (double)C[i].ref[1];
        printf("%s: p_ora=%.9f | wc*A -> %.9f (err=%+.2e) | tan(fc*A) -> %.9f (err=%+.2e)\n",
               C[i].nm, p_ora, (1-wp1)/(1+wp1), (1-wp1)/(1+wp1)-p_ora, (1-wp2)/(1+wp2), (1-wp2)/(1+wp2)-p_ora);
    }
    return 0;
}
