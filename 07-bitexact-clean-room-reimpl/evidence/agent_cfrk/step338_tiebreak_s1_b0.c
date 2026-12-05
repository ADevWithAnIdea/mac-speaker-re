#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static int run_one(const float *in2, const float *ref, size_t N, int mode) {
    // mode: 0=base, 1=s0_b0-1, 2=s1_b0-1, 3=s2_b0-1, 4=rb_minus_1ulp, 5=rf_plus_1ulp, 6=d_minus_1ulp, 7=x_minus_1ulp
    const int orders[3] = { 4, 4, 2 }, sidxs[3] = { 0, 1, 0 }, ishps[3] = { 1, 1, 0 };
    const double fcs[3] = { 7000.0, 7000.0, 13000.0 };
    double det_c[30];
    for (int s = 0; s < 3; s++) {
        float w0 = (float)(2.0 * M_PI * fcs[s] / 48000.0);
        float cw = cosf(w0), sw = sinf(w0);
        float sp = (float)sin(M_PI * (2 * sidxs[s] + 1) / (2.0 * orders[s]));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ishps[s] ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        if (mode == 1 && s == 0) b0 = u2f(f2u(b0) - 1);
        if (mode == 2 && s == 1) b0 = u2f(f2u(b0) - 1);
        if (mode == 3 && s == 2) b0 = u2f(f2u(b0) - 1);
        float b1 = ishps[s] ? (-2.0f * b0) : (2.0f * b0);
        for (int ch = 0; ch < 2; ch++) {
            det_c[s*10+ch*5+0]=b0; det_c[s*10+ch*5+1]=b1; det_c[s*10+ch*5+2]=b0;
            det_c[s*10+ch*5+3]=a1; det_c[s*10+ch*5+4]=a2;
        }
    }
    vDSP_biquadm_Setup ms = vDSP_biquadm_CreateSetup(det_c, 3, 2);
    static const uint32_t POST_HEX[5] = { 0x40251ee3u, 0xbfc94306u, 0xbe35e2fbu, 0xbee14fd8u, 0x3e8a4959u };
    static const uint32_t PRE_HEX[5]  = { 0x3ec672e7u, 0xbe2ea8e2u, 0x3dd66598u, 0xbf1c042cu, 0xbd8cff31u };
    double cpre[10], cpost[10];
    for (int ch = 0; ch < 2; ch++) for (int k = 0; k < 5; k++) {
        cpre[ch*5+k] = (double)u2f(PRE_HEX[k]); cpost[ch*5+k] = (double)u2f(POST_HEX[k]);
    }
    vDSP_biquadm_Setup de_pre = vDSP_biquadm_CreateSetup(cpre, 1, 2);
    vDSP_biquadm_Setup de_post = vDSP_biquadm_CreateSetup(cpost, 1, 2);
    float poly[4] = { -u2f(0x3e1d1a7f), 0.0f, u2f(0x3f818043), 0.0f };
    float clip = u2f(0x403dc28f);
    float max_sat_lin = (float)pow(10.0, 1.0 / 20.0);
    float bufL[512], bufR[512], tmpL[512], tmpR[512];
    float D = 0.0f;
    int diffs = 0;
    const int nblk = (int)((N + 511) / 512);
    for (int b = 0; b < nblk; b++) {
        size_t pos = (size_t)b * 512;
        size_t n = (pos + 512 <= N) ? 512 : (N - pos);
        float blk_pk = 0.0f;
        for (size_t i = 0; i < n; i++) {
            bufL[i] = in2[(pos+i)*2]; bufR[i] = in2[(pos+i)*2+1];
            if (fabsf(bufL[i]) > blk_pk) blk_pk = fabsf(bufL[i]);
            if (fabsf(bufR[i]) > blk_pk) blk_pk = fabsf(bufR[i]);
        }
        const float *ins[2] = { bufL, bufR }; float *outs[2] = { tmpL, tmpR };
        vDSP_biquadm(ms, ins, 1, outs, 1, n);
        float eL=0, eR=0, bL=0, bR=0;
        vDSP_svesq(bufL, 1, &eL, n); vDSP_svesq(bufR, 1, &eR, n);
        vDSP_svesq(tmpL, 1, &bL, n); vDSP_svesq(tmpR, 1, &bR, n);
        float rf = sqrtf((eL + eR) / (float)(2*n));
        float rb = sqrtf((bL + bR) / (float)(2*n));
        if (mode == 4 && rb > 0) rb = u2f(f2u(rb) - 1);
        if (mode == 5 && rf > 0) rf = u2f(f2u(rf) + 1);
        float x = rb / (rf + 1e-6f) + 1e-6f;
        if (mode == 7) x = u2f(f2u(x) - 1);
        float d = 20.0f * log10f(x);
        if (mode == 6) d = u2f(f2u(d) + 1); // more negative!
        float r = expf(-(float)n / 4800.0f);
        D = fmaf(1.0f - r, d - D, D);
        float s_db = 0.5f * (D + 30.0f);
        if (s_db > 0.0f) s_db = 0.0f; if (s_db < -5.0f) s_db = -5.0f;
        float blk_scale = (blk_pk > max_sat_lin) ? (max_sat_lin / blk_pk) : 1.0f;
        float blk_db = 20.0f * log10f(blk_scale + 1e-6f);
        float sf = expf((s_db + blk_db) * (float)(M_LN10 / 20.0));
        float inv_sf = 1.0f / sf;
        const float *di[2] = { bufL, bufR }; float *do2[2] = { bufL, bufR };
        vDSP_biquadm(de_pre, di, 1, do2, 1, n);
        for (size_t i = 0; i < n; i++) {
            float ul = bufL[i]*sf; if(ul>clip)ul=clip; else if(ul<-clip)ul=-clip; bufL[i]=ul;
            float ur = bufR[i]*sf; if(ur>clip)ur=clip; else if(ur<-clip)ur=-clip; bufR[i]=ur;
        }
        vDSP_vpoly(poly, 1, bufL, 1, bufL, 1, n, 3);
        vDSP_vpoly(poly, 1, bufR, 1, bufR, 1, n, 3);
        for (size_t i = 0; i < n; i++) { bufL[i] *= inv_sf; bufR[i] *= inv_sf; }
        vDSP_biquadm(de_post, di, 1, do2, 1, n);
        for (size_t i = 0; i < n; i++) {
            if (f2u(bufL[i]) != f2u(ref[(pos+i)*2+0])) diffs++;
            if (f2u(bufR[i]) != f2u(ref[(pos+i)*2+1])) diffs++;
        }
    }
    vDSP_biquadm_DestroySetup(ms); vDSP_biquadm_DestroySetup(de_pre); vDSP_biquadm_DestroySetup(de_post);
    return diffs;
}

int main(void) {
    const char *dir = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk";
    char p[512];
    const size_t N1 = 613134, N2 = 480000;
    float *in1 = malloc(N1*8), *r1 = malloc(N1*8), *in2 = malloc(N2*8), *r2 = malloc(N2*8);
    snprintf(p, sizeof(p), "%s/hf_in_syssounds.f32", dir); FILE *f=fopen(p,"rb"); fread(in1,4,N1*2,f); fclose(f);
    snprintf(p, sizeof(p), "%s/ref_hf_sat0_de12.f32", dir); f=fopen(p,"rb"); fread(r1,4,N1*2,f); fclose(f);
    snprintf(p, sizeof(p), "%s/hf_in_music_synth_v100_Poff.f32", dir); f=fopen(p,"rb"); fread(in2,4,N2*2,f); fclose(f);
    snprintf(p, sizeof(p), "%s/hf_ref0_de12_music_synth_v100_Poff.f32", dir); f=fopen(p,"rb"); fread(r2,4,N2*2,f); fclose(f);

    const char *mnames[] = {"0: base", "1: s0_b0-1", "2: s1_b0-1", "3: s2_b0-1", "4: rb-1ulp", "5: rf+1ulp", "6: d-1ulp", "7: x-1ulp"};
    for (int m = 0; m < 8; m++) {
        printf("%-14s | syssounds_de12=%6d | music_synth_de12=%6d\n",
               mnames[m], run_one(in1, r1, N1, m), run_one(in2, r2, N2, m));
    }
    return 0;
}
