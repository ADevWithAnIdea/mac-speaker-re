#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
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

int main(void) {
    /* 1. Check vDSP_biquadm(4-ch) bs=512 vs bs=1 on Slot 27 (Peaking cut -2.5dB @ 5500Hz Q=4)! */
    double s27[20];
    double c27[5] = {0.9718493819236755, -1.3567930459976196, 0.8315891623497009, -1.3627084493637085, 0.8077807426452637};
    for (int ch=0;ch<4;ch++) {
        if (ch==2) for (int j=0;j<5;j++) s27[ch*5+j]=c27[j];
        else { s27[ch*5]=1.0; for (int j=1;j<5;j++) s27[ch*5+j]=0.0; }
    }
    float in0[512]={0}, in2[512]={0}, o512[512], o1[512], dum[512]; in2[0]=1.0f;
    vDSP_biquadm_Setup st512 = vDSP_biquadm_CreateSetup(s27, 1, 4);
    const float *ins[4]={in0,in0,in2,in0}; float *outs[4]={dum,dum,o512,dum};
    vDSP_biquadm(st512, ins, 1, outs, 1, 512);
    vDSP_biquadm_DestroySetup(st512);

    vDSP_biquadm_Setup st1 = vDSP_biquadm_CreateSetup(s27, 1, 4);
    for (int i=0;i<512;i++) {
        const float *i1[4]={in0+i,in0+i,in2+i,in0+i}; float *oo[4]={dum+i,dum+i,o1+i,dum+i};
        vDSP_biquadm(st1, i1, 1, oo, 1, 1);
    }
    vDSP_biquadm_DestroySetup(st1);
    printf("vDSP_biquadm(4-ch, 1-sec) Slot 27: bs=512 vs bs=1 = %d/512\n", count_diffs(o512, o1));

    /* 2. Test Cytomic TPT SVF (float32 & double) on N2_6dB @ 32k!
       High-shelf SVF: A = 10^(g/40), g_svf = tan(pi*fc/fs) * sqrt(A), k = sqrt(2),
       a1 = 1/(1 + g*(g+k)), a2 = g*a1, a3 = g*a2, m0 = A*A, m1 = k*(1-A)*A, m2 = 1 - A*A! */
    float ref[512], out[512];
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/shelf32k_N2_6dB.f32", "rb");
    fread(ref, 4, 512, f); fclose(f);

    const double PId = 3.14159265358979323846;
    double A = pow(10.0, 6.0 / 40.0);
    double g_s = tan(PId * sqrt(6000.0 * 3000.0) / 48000.0) * sqrt(A);
    double k = sqrt(2.0);
    double a1 = 1.0 / (1.0 + g_s * (g_s + k));
    double a2 = g_s * a1, a3 = g_s * a2;
    double m0 = A*A, m1 = k*(1.0 - A)*A, m2 = 1.0 - A*A;

    float a1f=(float)a1, a2f=(float)a2, a3f=(float)a3, m0f=(float)m0, m1f=(float)m1, m2f=(float)m2;
    float ic1=0, ic2=0;
    for (int i=0;i<512;i++) {
        float x = (i==0)?1.0f:0.0f;
        float v3 = x - ic2;
        float v1 = a1f*ic1 + a2f*v3;
        float v2 = ic2 + a2f*ic1 + a3f*v3;
        ic1 = 2.0f*v1 - ic1;
        ic2 = 2.0f*v2 - ic2;
        out[i] = m0f*x + m1f*v1 + m2f*v2;
    }
    printf("Cytomic SVF f32 on N2_6dB: diffs=%d/512 (out[0]=%.9g ref[0]=%.9g, out[1]=%.9g ref[1]=%.9g)\n",
           count_diffs(out, ref), out[0], ref[0], out[1], ref[1]);
    return 0;
}
