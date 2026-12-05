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
static void run4(const double *secs, int nsec, float out2[512]) {
    double c4[16 * 20];
    for (int s = 0; s < nsec; s++)
        for (int ch = 0; ch < 4; ch++) {
            int base = s*20 + ch*5;
            if (ch == 2) for (int j=0;j<5;j++) c4[base+j] = secs[s*5+j];
            else { c4[base]=1.0; for (int j=1;j<5;j++) c4[base+j]=0.0; }
        }
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, (vDSP_Length)nsec, 4);
    float in0[512]={0}, in2[512]={0}, out0[512]; in2[0]=1.0f;
    const float *ins[4]={in0,in0,in2,in0}; float *outs[4]={out0,out0,out2,out0};
    vDSP_biquadm(st, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st);
}

static double score_ulp(const float *a, const float *b, int *diffs_out) {
    double s = 0; int d = 0;
    for (int i = 0; i < 512; i++) {
        int u = abs(ulpd(a[i], b[i]));
        if (u) d++;
        /* Weight head + tail log-ulp */
        s += (i < 60 ? 10.0 : 1.0) * log1p((double)u);
    }
    if (diffs_out) *diffs_out = d;
    return s;
}

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    const double PId = 3.14159265358979323846;

    /* 1. Check N2_6dB tail pole (fit 2nd-order a1, a2 on t=120..180 vs t=3..30!) */
    {
        float ref[512]; char p[256];
        snprintf(p, sizeof(p), "%s/shelf32k_N2_6dB.f32", S);
        FILE *f = fopen(p, "rb"); fread(ref, 4, 512, f); fclose(f);
        int ranges[3][2] = {{3, 30}, {50, 100}, {120, 175}};
        printf("=== N2_6dB 2nd-order poles across time ranges ===\n");
        for (int r = 0; r < 3; r++) {
            double s11=0,s12=0,s22=0,r1=0,r2=0;
            for (int n=ranges[r][0]; n<ranges[r][1]; n++) {
                double x1=ref[n-1], x2=ref[n-2], y=-ref[n];
                s11+=x1*x1; s12+=x1*x2; s22+=x2*x2; r1+=x1*y; r2+=x2*y;
            }
            double det = s11*s22 - s12*s12;
            double a1 = (r1*s22 - r2*s12)/det, a2 = (s11*r2 - s12*r1)/det;
            printf("  t=[%3d..%3d]: a1=%.9f  a2=%.9f\n", ranges[r][0], ranges[r][1], a1, a2);
        }
        double wc = tan(PId * sqrt(6000.0*3000.0) / 48000.0), c = sqrt(2.0);
        double dc = 1.0 + c*wc + wc*wc;
        printf("  wc complex pole: a1=%.9f  a2=%.9f\n", 2.0*(wc*wc-1.0)/dc, (1.0-c*wc+wc*wc)/dc);
    }

    /* 2. L2-ULP search on N1_6dB for fwd(A,A) and rev(A,A) and fwd(1,G) and fwd(G,1)! */
    {
        float ref[512], out[512]; char p[256];
        snprintf(p, sizeof(p), "%s/shelf_N1_6dB.f32", S);
        FILE *f = fopen(p, "rb"); fread(ref, 4, 512, f); fclose(f);
        double wc = tan(PId * 2000.0 / 48000.0);
        double G = pow(10.0, 6.0 / 20.0), A = sqrt(G);
        double wp = wc * A, wz = wc / A;
        double dA = 1.0 + wp, dB = 1.0 + wc;
        double splits[3][2] = {{A, A}, {1.0, G}, {G, 1.0}};
        const char *snm[3] = {"A,A", "1,G", "G,1"};
        printf("\n=== N1_6dB smooth-ULP descent ===\n");
        for (int gs = 0; gs < 3; gs++)
        for (int rev = 0; rev < 2; rev++) {
            float orig[6], cur[6];
            float fwd[6] = {
                (float)(splits[gs][0]*(1+wc)/dA), (float)(splits[gs][0]*(wc-1)/dA), (float)((wp-1)/dA),
                (float)(splits[gs][1]*(1+wz)/dB), (float)(splits[gs][1]*(wz-1)/dB), (float)((wc-1)/dB)
            };
            if (!rev) memcpy(orig, fwd, 24);
            else { orig[0]=fwd[3]; orig[1]=fwd[4]; orig[2]=fwd[5]; orig[3]=fwd[0]; orig[4]=fwd[1]; orig[5]=fwd[2]; }
            memcpy(cur, orig, 24);
            int bdf = 512;
            double t0[10] = {cur[0],cur[1],0,cur[2],0, cur[3],cur[4],0,cur[5],0};
            run4(t0, 2, out);
            double best = score_ulp(out, ref, &bdf);
            for (int iter = 0; iter < 15 && bdf > 0; iter++) {
                int imp = 0;
                for (int a = 0; a < 6; a++)
                for (int b = a+1; b < 6; b++) {
                    float oa = cur[a], ob = cur[b]; int ba=0, bb=0;
                    for (int da=-3; da<=3; da++)
                    for (int db=-3; db<=3; db++) {
                        if (!da && !db) continue;
                        cur[a] = step(oa, da); cur[b] = step(ob, db);
                        double t[10] = {cur[0],cur[1],0,cur[2],0, cur[3],cur[4],0,cur[5],0};
                        run4(t, 2, out);
                        int df; double sc = score_ulp(out, ref, &df);
                        if (sc < best - 1e-9) { best = sc; bdf = df; ba = da; bb = db; imp = 1; }
                    }
                    cur[a] = step(oa, ba); cur[b] = step(ob, bb);
                }
                if (!imp) break;
            }
            printf("  %s(%s): diffs=%3d/512 score=%.1f ulps=(%+d,%+d,%+d | %+d,%+d,%+d) c=[%.9g,%.9g,%.9g | %.9g,%.9g,%.9g]\n",
                   rev?"rev":"fwd", snm[gs], bdf, best,
                   ulpd(cur[0],orig[0]), ulpd(cur[1],orig[1]), ulpd(cur[2],orig[2]),
                   ulpd(cur[3],orig[3]), ulpd(cur[4],orig[4]), ulpd(cur[5],orig[5]),
                   cur[0],cur[1],cur[2], cur[3],cur[4],cur[5]);
        }
    }
    return 0;
}
