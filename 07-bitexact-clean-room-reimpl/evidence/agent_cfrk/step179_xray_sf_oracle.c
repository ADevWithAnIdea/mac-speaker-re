#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static float *load_f32(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = (float *)malloc((size_t)sz);
    fread(p, 1, (size_t)sz, f); fclose(f);
    *out_n = (size_t)sz / 4;
    return p;
}

static vDSP_biquadm_Setup make_det_setup(int coef_mode) {
    double det_c[30];
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float fcs[3] = {7000.0f, 7000.0f, 13000.0f};
    const int ords[3] = {4, 4, 2};
    const int ks[3] = {0, 1, 0};
    const int ishps[3] = {1, 1, 0};
    for (int s = 0; s < 3; s++) {
        double b0, b1, b2, a1, a2;
        if (coef_mode == 0) {
            float w0 = 2.0f * PIf * fcs[s] / 48000.0f;
            float cw = cosf(w0), sw = sinf(w0);
            float sp = (float)sin((2 * ks[s] + 1) * PId / (2.0 * ords[s]));
            float a2f = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
            float a1f = -(1.0f + a2f) * cw;
            float b0f = ishps[s] ? (((1.0f - a1f) + a2f) * 0.25f) : (((1.0f + a2f) + a1f) * 0.25f);
            float b1f = ishps[s] ? (-2.0f * b0f) : (2.0f * b0f);
            b0 = b0f; b1 = b1f; b2 = b0f; a1 = a1f; a2 = a2f;
        } else {
            double K = tan(PId * fcs[s] / 48000.0);
            double K2 = K * K;
            double c = 2.0 * sin(PId * (2 * ks[s] + 1) / (2.0 * ords[s]));
            double norm = 1.0 / (1.0 + c * K + K2);
            b0 = (ishps[s] ? 1.0 : K2) * norm;
            b1 = (ishps[s] ? -2.0 : 2.0) * b0;
            b2 = b0;
            a1 = 2.0 * (K2 - 1.0) * norm;
            a2 = (1.0 - c * K + K2) * norm;
        }
        for (int c = 0; c < 2; c++) {
            det_c[s*10 + c*5 + 0] = b0; det_c[s*10 + c*5 + 1] = b1; det_c[s*10 + c*5 + 2] = b2;
            det_c[s*10 + c*5 + 3] = a1; det_c[s*10 + c*5 + 4] = a2;
        }
    }
    return vDSP_biquadm_CreateSetup(det_c, 3, 2);
}

int main(void) {
    size_t n4 = 0, nr = 0;
    float *in4 = load_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/08_Tone3.f32", &n4);
    float *ref = load_f32("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/ref_hf_sat0_de0.f32", &nr);
    size_t nf = n4 / 4;
    float *xL = malloc(nf*4), *xR = malloc(nf*4);
    for (size_t i = 0; i < nf; i++) { xL[i] = in4[4*i+2]; xR[i] = in4[4*i+3]; }

    vDSP_biquadm_Setup det = make_det_setup(1);
    float *bpL = malloc(nf*4), *bpR = malloc(nf*4);
    for (size_t pos = 0; pos < nf; pos += 512) {
        size_t n = (nf - pos < 512) ? (nf - pos) : 512;
        const float *ins[2] = {xL+pos, xR+pos}; float *outs[2] = {bpL+pos, bpR+pos};
        vDSP_biquadm(det, ins, 1, outs, 1, n);
    }

    float sat_poly[4] = {-u2f(0x3e1d1a7fu), 0.0f, u2f(0x3f818043u), 0.0f};
    float sat_clamp = u2f(0x403dc28fu);

    /* For every block on FULL system_sounds, find the EXACT oracle sf (by testing sf +- 20 ULP!)
     * and inspect the distribution of (sf_oracle - sf_model) in ULPs! */
    float Df = 0.0f;
    double Dd = 0.0;
    int hist[21] = {0}; /* -10..+10 */
    int n_active = 0, n_shown = 0;
    for (size_t pos = 0; pos < nf; pos += 512) {
        size_t n = (nf - pos < 512) ? (nf - pos) : 512;
        const float *inL = xL+pos, *inR = xR+pos, *pL = bpL+pos, *pR = bpR+pos;
        float eL=0, eR=0, b1=0, b2=0;
        vDSP_svesq(inL,1,&eL,n); vDSP_svesq(inR,1,&eR,n);
        vDSP_svesq(pL,1,&b1,n); vDSP_svesq(pR,1,&b2,n);
        float rf = sqrtf((eL+eR)/(float)(2*n)), rb = sqrtf((b1+b2)/(float)(2*n));
        float rat = rb / (rf + 1e-6f) + 1e-6f, one = 1.0f, d_f = 0;
        vDSP_vdbcon(&rat, 1, &one, &d_f, 1, 1, 1);
        float r = expf(-(float)n / 4800.0f), omr = 1.0f - r;
        Df = fmaf(omr, d_f - Df, Df);
        double d_d = 20.0 * log10((double)rb / ((double)rf + 1e-6) + 1e-6);
        double rd = exp(-(double)n / 4800.0);
        Dd = rd * Dd + (1.0 - rd) * d_d;

        float s_db = 0.5f * (Df + 30.0f);
        if (s_db > 0.0f) s_db = 0.0f; else if (s_db < -5.0f) s_db = -5.0f;
        float sf0 = (float)(pow(10.0, (double)s_db / 20.0) * (double)(1.0f + 1e-6f));

        /* Check if sf0 gives 0 diffs, else search sf0 + du for du in -10..+10 */
        int best_du = 999, best_bd = 999999;
        for (int du = -10; du <= 10; du++) {
            float sf = u2f(f2u(sf0) + (uint32_t)du);
            float inv_sf = 1.0f / sf;
            float wL[512], wR[512];
            for (size_t i=0;i<n;i++) {
                float uL=inL[i]*sf; if(uL>sat_clamp)uL=sat_clamp; else if(uL<-sat_clamp)uL=-sat_clamp;
                float uR=inR[i]*sf; if(uR>sat_clamp)uR=sat_clamp; else if(uR<-sat_clamp)uR=-sat_clamp;
                wL[i]=uL; wR[i]=uR;
            }
            vDSP_vpoly(sat_poly,1,wL,1,wL,1,n,3);
            vDSP_vpoly(sat_poly,1,wR,1,wR,1,n,3);
            int bd = 0;
            for (size_t i=0;i<n;i++) {
                if (f2u(wL[i]*inv_sf) != f2u(ref[(pos+i)*2])) bd++;
                if (f2u(wR[i]*inv_sf) != f2u(ref[(pos+i)*2+1])) bd++;
            }
            if (bd < best_bd) { best_bd = bd; best_du = du; }
            if (bd == 0) break;
        }
        if (best_bd == 0) {
            if (s_db > -5.0f && s_db < 0.0f) {
                n_active++;
                hist[best_du + 10]++;
                if (best_du != 0 && n_shown < 20) {
                    n_shown++;
                    /* Compute exact D implied by best_du! */
                    float sf_or = u2f(f2u(sf0) + (uint32_t)best_du);
                    double sdb_or = 20.0 * log10((double)sf_or / (double)(1.0f + 1e-6f));
                    double D_or = 2.0 * sdb_or - 30.0;
                    printf("blk %4zu: rf=%.4e rb=%.4e d_f=%9.5f | Df=%10.6f Dd=%10.6f D_or=%10.6f (D_or-Df=%+.2e, D_or-Dd=%+.2e) | sf_du=%+d\n",
                           pos/512, rf, rb, d_f, Df, Dd, D_or, D_or-Df, D_or-Dd, best_du);
                }
            }
        } else {
            printf("blk %4zu: NO 0-ULP sf FOUND! best_du=%+d best_bd=%d (s_db=%.5f)\n", pos/512, best_du, best_bd, s_db);
        }
    }
    printf("\nActive transition blocks (-5 < s_db < 0): %d\n", n_active);
    printf("Histogram of (sf_oracle - sf_model) in ULPs:\n");
    for (int i = 0; i <= 20; i++) if (hist[i]) printf("  du=%+3d: %d blocks\n", i-10, hist[i]);
    return 0;
}
