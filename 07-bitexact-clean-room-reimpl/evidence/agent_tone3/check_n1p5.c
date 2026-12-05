#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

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

static void score(const char *nm, const float *out, const float *ref) {
    double ss=0, sd=0; float ma=0; int d=0;
    for (int i=0;i<512;i++) {
        uint32_t a,b; memcpy(&a,&out[i],4); memcpy(&b,&ref[i],4);
        if (a!=b) d++;
        float e = fabsf(out[i]-ref[i]); if (e>ma) ma=e;
        ss += (double)ref[i]*ref[i]; sd += (double)(out[i]-ref[i])*(out[i]-ref[i]);
    }
    printf("  %-26s: snr=%7.2f dB  max=%.3e  diffs=%3d/512\n", nm, sd>0?10*log10(ss/sd):999, ma, d);
}

int main(void) {
    float ref[512], out[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/shelf_N1p5.f32", "rb");
    fread(ref, 4, 512, f); fclose(f);

    const double PId = 3.14159265358979323846;
    double N = 1.5, G = pow(10.0, 4.5 / 20.0);
    double wc = tan(PId * sqrt(6000.0 * 3000.0) / 48000.0);

    /* Compare:
       A) Linear interp th = 0.5 * (0 + pi/4) = pi/8 (our current formula)
       B) Direct continuous th = pi * (N - 1) / (2*N) = pi/6
       C) 2nd-order + 1st-order vs 1st-order + 2nd-order */
    double ths[2] = { PId / 8.0, PId / 6.0 };
    const char *tnm[2] = { "lin_interp(pi/8)", "direct(pi/6)" };
    for (int ti = 0; ti < 2; ti++) {
        double c = 2.0 * cos(ths[ti]);
        double gp = pow(G, 1.0 / (2.0 * N)), sc2 = pow(G, 2.0 / N);
        double wz2 = wc / gp, wp2 = wc * gp, dp2 = 1.0 + c*wp2 + wp2*wp2;
        double rem = -0.5;
        double gr = pow(G, rem / (2.0 * N)), sc1 = pow(G, rem / N);
        double wz1 = wc / gr, wp1 = wc * gr, dp1 = 1.0 + wp1;
        double s_21[10] = {
            sc2*(1+c*wz2+wz2*wz2)/dp2, sc2*2*(wz2*wz2-1)/dp2, sc2*(1-c*wz2+wz2*wz2)/dp2, 2*(wp2*wp2-1)/dp2, (1-c*wp2+wp2*wp2)/dp2,
            sc1*(1+wz1)/dp1, sc1*(wz1-1)/dp1, 0, (wp1-1)/dp1, 0
        };
        double s_12[10]; memcpy(s_12, s_21+5, 40); memcpy(s_12+5, s_21, 40);
        char buf[64];
        run4(s_21, 2, out); snprintf(buf, sizeof(buf), "%s [2nd, 1st]", tnm[ti]); score(buf, out, ref);
        run4(s_12, 2, out); snprintf(buf, sizeof(buf), "%s [1st, 2nd]", tnm[ti]); score(buf, out, ref);
    }
    return 0;
}
