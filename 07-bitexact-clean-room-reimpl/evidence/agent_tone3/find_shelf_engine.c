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
static int count_diffs(const float *a, const float *b) {
    int d = 0; for (int i = 0; i < 512; i++) if (ulpd(a[i], b[i])) d++;
    return d;
}
static float step(float x, int d) {
    while (d > 0) { x = nextafterf(x, 1e30f); d--; }
    while (d < 0) { x = nextafterf(x, -1e30f); d++; }
    return x;
}

static void run_eng(int eng, const float cf[5], float out[512]) {
    double cd[5] = {cf[0], cf[1], cf[2], cf[3], cf[4]};
    if (eng == 0) { /* TDF2 f32 nofma */
        float z1=0, z2=0;
        for (int i=0;i<512;i++) {
            float x = (i==0)?1.0f:0.0f;
            float y = cf[0]*x + z1;
            z1 = cf[1]*x - cf[3]*y + z2;
            z2 = cf[2]*x - cf[4]*y;
            out[i] = y;
        }
    } else if (eng == 1) { /* TDF2 f32 fma */
        float z1=0, z2=0;
        for (int i=0;i<512;i++) {
            float x = (i==0)?1.0f:0.0f;
            float y = fmaf(cf[0], x, z1);
            z1 = fmaf(-cf[3], y, fmaf(cf[1], x, z2));
            z2 = fmaf(-cf[4], y, cf[2]*x);
            out[i] = y;
        }
    } else if (eng == 2) { /* DF1 f32 nofma */
        float x1=0,x2=0,y1=0,y2=0;
        for (int i=0;i<512;i++) {
            float x = (i==0)?1.0f:0.0f;
            float y = cf[0]*x + cf[1]*x1 + cf[2]*x2 - cf[3]*y1 - cf[4]*y2;
            x2=x1; x1=x; y2=y1; y1=y; out[i]=y;
        }
    } else if (eng == 3) { /* DF1 f32 fma */
        float x1=0,x2=0,y1=0,y2=0;
        for (int i=0;i<512;i++) {
            float x = (i==0)?1.0f:0.0f;
            float y = fmaf(-cf[4], y2, fmaf(-cf[3], y1, fmaf(cf[2], x2, fmaf(cf[1], x1, cf[0]*x))));
            x2=x1; x1=x; y2=y1; y1=y; out[i]=y;
        }
    } else if (eng == 4) { /* DF2 f32 nofma */
        float w1=0,w2=0;
        for (int i=0;i<512;i++) {
            float x = (i==0)?1.0f:0.0f;
            float w = x - cf[3]*w1 - cf[4]*w2;
            float y = cf[0]*w + cf[1]*w1 + cf[2]*w2;
            w2=w1; w1=w; out[i]=y;
        }
    } else if (eng == 5) { /* vDSP_biquad */
        vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(cd, 1);
        float in[512]={0}, dly[4]={0}; in[0]=1.0f;
        vDSP_biquad(st, dly, in, 1, out, 1, 512);
        vDSP_biquad_DestroySetup(st);
    } else if (eng == 6) { /* vDSP_deq22 */
        float in[514]={0}, tmp[514]={0}; in[2]=1.0f;
        vDSP_deq22(in, 1, cf, tmp, 1, 512);
        memcpy(out, tmp+2, 512*sizeof(float));
    } else if (eng == 7) { /* vDSP_biquadm(1-ch) */
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(cd, 1, 1);
        float in[512]={0}; in[0]=1.0f;
        const float *ins[1]={in}; float *outs[1]={out};
        vDSP_biquadm(st, ins, 1, outs, 1, 512);
        vDSP_biquadm_DestroySetup(st);
    } else if (eng == 8) { /* vDSP_biquadm(4-ch) */
        double c4[20];
        for (int ch=0;ch<4;ch++) {
            if (ch==2) for (int j=0;j<5;j++) c4[ch*5+j]=cd[j];
            else { c4[ch*5]=1.0; for (int j=1;j<5;j++) c4[ch*5+j]=0.0; }
        }
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c4, 1, 4);
        float in0[512]={0}, in2[512]={0}, o0[512]; in2[0]=1.0f;
        const float *ins[4]={in0,in0,in2,in0}; float *outs[4]={o0,o0,out,o0};
        vDSP_biquadm(st, ins, 1, outs, 1, 512);
        vDSP_biquadm_DestroySetup(st);
    }
}

int main(void) {
    float ref[512], out[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/shelf32k_N2_6dB.f32", "rb");
    fread(ref, 4, 512, f); fclose(f);

    const double PId = 3.14159265358979323846;
    double wc = tan(PId * sqrt(6000.0 * 3000.0) / 48000.0);
    double G = pow(10.0, 6.0 / 20.0), gp = pow(G, 0.25), c = sqrt(2.0);
    double wz = wc / gp, wp = wc * gp, dp = 1.0 + c*wp + wp*wp;
    float cf[5] = {
        (float)(G*(1.0 + c*wz + wz*wz)/dp),
        (float)(G*2.0*(wz*wz - 1.0)/dp),
        (float)(G*(1.0 - c*wz + wz*wz)/dp),
        (float)(2.0*(wp*wp - 1.0)/dp),
        (float)((1.0 - c*wp + wp*wp)/dp)
    };
    const char *names[9] = {"TDF2_nf","TDF2_fma","DF1_nf","DF1_fma","DF2_nf","vDSP_biquad","vDSP_deq22","bqm_1ch","bqm_4ch"};
    for (int eng = 0; eng < 9; eng++) {
        int best = 999; float bc[5]={0};
        for (int d0=-2;d0<=2;d0++)
        for (int d1=-2;d1<=2;d1++)
        for (int d2=-2;d2<=2;d2++)
        for (int d3=-2;d3<=2;d3++)
        for (int d4=-2;d4<=2;d4++) {
            float tc[5] = {step(cf[0],d0), step(cf[1],d1), step(cf[2],d2), step(cf[3],d3), step(cf[4],d4)};
            run_eng(eng, tc, out);
            int df = count_diffs(out, ref);
            if (df < best) { best = df; memcpy(bc, tc, 20); }
        }
        printf("%-12s: best=%3d/512  ulps=(%d,%d,%d,%d,%d)\n", names[eng], best,
               ulpd(bc[0],cf[0]), ulpd(bc[1],cf[1]), ulpd(bc[2],cf[2]), ulpd(bc[3],cf[3]), ulpd(bc[4],cf[4]));
    }
    return 0;
}
