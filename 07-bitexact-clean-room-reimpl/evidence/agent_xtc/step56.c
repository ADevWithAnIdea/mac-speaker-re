
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL; posix_memalign(&p, 4096, (n + 128)*4); memset(p, 0, (n + 128)*4);
    return (float *)p;
}

static void convN_sh256(int Ndft, const float *h, int Ntaps, float *out512) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, Ndft, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, Ndft, vDSP_DFT_INVERSE);
    int N2 = Ndft / 2;
    float *tmp = a64(Ndft), *out = a64(Ndft);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / (float)(4 * Ndft);

    /* hoff = 512, xoff = Ndft - 512, roff = 0 */
    memcpy(tmp + 512, h, Ntaps * 4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);

    memset(tmp, 0, Ndft * 4); tmp[(Ndft - 512) + 256] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    memcpy(out512, out, 512 * 4);

    free(tmp); free(out); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}

static void cmp(const char *tag, const float *ref, const float *out, int s, int e) {
    int eq = 0, mu = 0; float mx = 0; double ss=0, sn=0, sr=0, so=0, cro=0;
    for (int i = s; i < e; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out[i], 4);
        double d = (double)ref[i] - (double)out[i];
        ss += (double)ref[i]*(double)ref[i]; sn += d*d;
        sr += (double)ref[i]*(double)ref[i]; so += (double)out[i]*(double)out[i]; cro += (double)ref[i]*(double)out[i];
        if (ua == ub) eq++;
        else {
            float fd = fabsf(ref[i] - out[i]); if (fd > mx) mx = fd;
            if ((ua>>31)==(ub>>31)) { int u = abs((int)ua - (int)ub); if (u > mu) mu = u; }
            else mu = 999999;
        }
    }
    double snr = (sn > 0) ? 10.0 * log10(ss / sn) : 999.0;
    double corr = (sr > 0 && so > 0) ? cro / sqrt(sr * so) : 0.0;
    printf("  %-48s | eq=%3d/%d mu=%6d mx=%.2e SNR=%6.2f r=%+.4f\n", tag, eq, e-s, mu, mx, snr, corr);
}

void run_tests(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
               const float *ref_mix0_no, const float *refL_no, const float *refR_no,
               const float *refL_opt, const float *refR_opt) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], out512[512];

    printf("=== 1. Mix=0%% BypassFIRopt=1: Conv1536 vs Conv1920 vs Conv2048 ===\n");
    for (int k = 0; k < 512; k++) { r512[k] = 1.0f; i512[k] = 0.0f; }
    i512[0] = 1.0f;
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
    float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
    int ndfts[3] = {1536, 1920, 2048};
    for (int i = 0; i < 3; i++) {
        convN_sh256(ndfts[i], h1k, 1023, out512);
        char tag[64]; snprintf(tag, sizeof(tag), "Mix=0%% noopt Conv%d [193..511]", ndfts[i]);
        cmp(tag, ref_mix0_no, out512, 193, 512);
    }

    printf("\n=== 2. Stage A gd=0%% BypassFIRopt=1: Conv1536 vs Conv2048 ===\n");
    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? refR_no : refL_no;
        memcpy(r512, Wr, 512*4); memcpy(i512, Wi, 512*4);
        r512[0] = ch ? 0.0f : 1.0f;
        i512[0] = (ch ? +1.0f : -1.0f) * hypotf(Wr[511], Wi[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        for (int i = 0; i < 3; i++) {
            convN_sh256(ndfts[i], h1k, 1023, out512);
            char tag[64]; snprintf(tag, sizeof(tag), "%s noopt Conv%d [193..511]", ch?"R":"L", ndfts[i]);
            cmp(tag, ref, out512, 193, 512);
        }
    }

    printf("\n=== 3. Stage A gd=0%% opt=ON (95 taps): r0=1.0 vs r0=0.0 + zero-tail corr! ===\n");
    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? refR_opt : refL_opt;
        float tgt = ch ? 0.0f : 1.0f;
        for (int use_r0 = 0; use_r0 < 2; use_r0++) {
            memcpy(r512, Wr, 512*4); memcpy(i512, Wi, 512*4);
            if (use_r0) r512[0] = tgt;
            i512[0] = (ch ? +1.0f : -1.0f) * hypotf(Wr[511], Wi[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            float h95[95]; memcpy(h95, h1k, 95*4);
            float s = 0; vDSP_sve(h95, 1, &s, 95);
            float dc = (tgt - s) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            convN_sh256(640, h95, 95, out512);
            char tag[64];
            snprintf(tag, sizeof(tag), "%s opt r0=%d taps [256..350]", ch?"R":"L", use_r0);
            cmp(tag, ref, out512, 256, 351);
            snprintf(tag, sizeof(tag), "%s opt r0=%d tail [351..511]", ch?"R":"L", use_r0);
            cmp(tag, ref, out512, 351, 512);
        }
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
