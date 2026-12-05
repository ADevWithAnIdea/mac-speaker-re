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
static float step(float x, int d) {
    while (d > 0) { x = nextafterf(x, 1e30f); d--; }
    while (d < 0) { x = nextafterf(x, -1e30f); d++; }
    return x;
}
static int run_4ch_diff(const double *secs, int nsec, const float *ref, float *out2_opt) {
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
    if (out2_opt) memcpy(out2_opt, out2, 512*4);
    int d = 0; for (int i=0;i<512;i++) if (ulpd(out2[i], ref[i])) d++;
    return d;
}

static void search_2sec(const char *tag, float s[6], const float *ref) {
    float cur[6]; memcpy(cur, s, 24);
    double sd[10] = {cur[0],cur[1],0,cur[2],0, cur[3],cur[4],0,cur[5],0};
    int best = run_4ch_diff(sd, 2, ref, NULL);
    /* Coordinate + pair descent with radius ±8 ULP */
    for (int iter = 0; iter < 6 && best > 0; iter++) {
        int improved = 0;
        for (int a = 0; a < 6; a++) {
            float oa = cur[a]; int ba = 0;
            for (int da = -8; da <= 8; da++) {
                cur[a] = step(oa, da);
                double t[10] = {cur[0],cur[1],0,cur[2],0, cur[3],cur[4],0,cur[5],0};
                int df = run_4ch_diff(t, 2, ref, NULL);
                if (df < best) { best = df; ba = da; improved = 1; }
            }
            cur[a] = step(oa, ba);
        }
        /* Pairwise */
        for (int a = 0; a < 6 && best > 0; a++)
        for (int b = a+1; b < 6 && best > 0; b++) {
            float oa = cur[a], ob = cur[b]; int ba = 0, bb = 0;
            for (int da = -3; da <= 3; da++)
            for (int db = -3; db <= 3; db++) {
                cur[a] = step(oa, da); cur[b] = step(ob, db);
                double t[10] = {cur[0],cur[1],0,cur[2],0, cur[3],cur[4],0,cur[5],0};
                int df = run_4ch_diff(t, 2, ref, NULL);
                if (df < best) { best = df; ba = da; bb = db; improved = 1; }
            }
            cur[a] = step(oa, ba); cur[b] = step(ob, bb);
        }
        if (!improved) break;
    }
    printf("  %-24s best=%3d/512  ulps=(%+d,%+d,%+d | %+d,%+d,%+d)  c=[%.9g,%.9g,%.9g | %.9g,%.9g,%.9g]\n",
           tag, best,
           ulpd(cur[0],s[0]), ulpd(cur[1],s[1]), ulpd(cur[2],s[2]),
           ulpd(cur[3],s[3]), ulpd(cur[4],s[4]), ulpd(cur[5],s[5]),
           cur[0],cur[1],cur[2], cur[3],cur[4],cur[5]);
}

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    const double PId = 3.14159265358979323846;

    struct { const char *nm; const char *file; double g, f0, f1; } cases[2] = {
        {"N1_6dB",  "shelf_N1_6dB.f32",     6.0, 4000.0, 1000.0},
        {"N1_orig", "shelf32k_N1_orig.f32", 1.3668289184570312, 1539.9212646484375, 1026.6142578125},
    };
    for (int ci = 0; ci < 2; ci++) {
        float ref[512]; char p[256];
        snprintf(p, sizeof(p), "%s/%s", S, cases[ci].file);
        FILE *f = fopen(p, "rb"); fread(ref, 4, 512, f); fclose(f);
        double wc = tan(PId * sqrt(cases[ci].f0 * cases[ci].f1) / 48000.0);
        double G = pow(10.0, cases[ci].g / 20.0), A = sqrt(G);
        double wp = wc * A, wz = wc / A;
        double dA = 1.0 + wp, dB = 1.0 + wc;
        printf("=== %s ===\n", cases[ci].nm);
        /* 4 gain splits x 2 orders */
        double splits[4][2] = {{A, A}, {1.0, G}, {G, 1.0}, {1.0/A, G*A}};
        const char *snm[4] = {"A,A", "1,G", "G,1", "1/A,GA"};
        for (int gs = 0; gs < 4; gs++) {
            float s_fwd[6] = {
                (float)(splits[gs][0]*(1.0+wc)/dA), (float)(splits[gs][0]*(wc-1.0)/dA), (float)((wp-1.0)/dA),
                (float)(splits[gs][1]*(1.0+wz)/dB), (float)(splits[gs][1]*(wz-1.0)/dB), (float)((wc-1.0)/dB)
            };
            float s_rev[6] = { s_fwd[3], s_fwd[4], s_fwd[5], s_fwd[0], s_fwd[1], s_fwd[2] };
            char t1[64], t2[64];
            snprintf(t1, sizeof(t1), "fwd(%s)", snm[gs]);
            snprintf(t2, sizeof(t2), "rev(%s)", snm[gs]);
            search_2sec(t1, s_fwd, ref);
            search_2sec(t2, s_rev, ref);
        }
    }
    return 0;
}
