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

int main(void) {
    const char *S = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3";
    const double PId = 3.14159265358979323846;
    const float PIf = 3.14159265358979323846f;

    float ref[512], out[512];
    char p[256];
    snprintf(p, sizeof(p), "%s/shelf_N1_6dB.f32", S);
    FILE *f = fopen(p, "rb"); fread(ref, 4, 512, f); fclose(f);

    printf("N1_6dB ORACLE: h[0]=%.9g h[1]=%.9g h[2]=%.9g h[250]=%+.6e h[270]=%+.6e\n",
           ref[0], ref[1], ref[2], ref[250], ref[270]);

    double wc = tan(PId * 2000.0 / 48000.0);
    double G = pow(10.0, 6.0 / 20.0), A = sqrt(G);
    double wp = wc * A, wz = wc / A;
    double dA = 1.0 + wp, dB = 1.0 + wc;

    /* Test ALL 2-sec formulas (exact f64, f32 cot, f32 tan, PIf, etc.) and print h[0], h[1], h[250], h[270]! */
    double splits[4][2] = {{A, A}, {1.0, G}, {G, 1.0}, {1.0/A, G*A}};
    const char *snm[4] = {"A,A", "1,G", "G,1", "1/A,GA"};
    for (int gs = 0; gs < 4; gs++) {
        for (int rev = 0; rev < 2; rev++) {
            double sA[5] = {splits[gs][0]*(1+wc)/dA, splits[gs][0]*(wc-1)/dA, 0, (wp-1)/dA, 0};
            double sB[5] = {splits[gs][1]*(1+wz)/dB, splits[gs][1]*(wz-1)/dB, 0, (wc-1)/dB, 0};
            double s2[10];
            if (!rev) { memcpy(s2, sA, 40); memcpy(s2+5, sB, 40); }
            else      { memcpy(s2, sB, 40); memcpy(s2+5, sA, 40); }
            run4(s2, 2, out);
            printf("  %s(%-6s): h[0]=%.9g(d=%+.2e) h[1]=%.9g(d=%+.2e) h[250]=%+.4e h[270]=%+.4e\n",
                   rev?"rev":"fwd", snm[gs], out[0], out[0]-ref[0], out[1], out[1]-ref[1], out[250], out[270]);
        }
    }

    /* WAIT A SECOND!! Check what happens if sec0 and sec1 are computed in float32 via cot_w (like 1st-order Butterworth!)
       OR via f32 tan(PIf*fc/fs) OR via ALLPASS/RBJ! */
    for (int m = 0; m < 6; m++) {
        double w = (m & 1) ? tan((double)PIf * 2000.0 / 48000.0) : wc;
        double Gm = (m & 2) ? (double)powf(10.0f, 6.0f/20.0f) : G;
        double Am = (m & 2) ? (double)sqrtf((float)Gm) : A;
        float cc = (float)(1.0 / w);
        float cp = (float)(1.0 / (w * Am));
        float cz = (float)(1.0 / (w / Am));
        float d0, d1;
        double s2[10];
        if (m < 4) {
            /* f32 cot form: (1+cc)/(1+cp) = A*(1+w)/(1+wp)! */
            d0 = 1.0f + cp; d1 = 1.0f + cc;
            s2[0] = (1.0f+cc)/d0; s2[1] = (1.0f-cc)/d0; s2[2]=0; s2[3]=(1.0f-cp)/d0; s2[4]=0;
            s2[5] = (1.0f+cz)/d1; s2[6] = (1.0f-cz)/d1; s2[7]=0; s2[8]=(1.0f-cc)/d1; s2[9]=0;
        } else if (m == 4) {
            /* f32 tan form! */
            float wf = (float)w, wpf = wf*(float)Am, wzf = wf/(float)Am;
            d0 = 1.0f + wpf; d1 = 1.0f + wf;
            s2[0] = (float)Am*(1.0f+wf)/d0; s2[1] = (float)Am*(wf-1.0f)/d0; s2[2]=0; s2[3]=(wpf-1.0f)/d0; s2[4]=0;
            s2[5] = (float)Am*(1.0f+wzf)/d1; s2[6] = (float)Am*(wzf-1.0f)/d1; s2[7]=0; s2[8]=(wf-1.0f)/d1; s2[9]=0;
        } else {
            /* f32 (1+w)/(1/A+w) and (A+w)/(1+w) */
            float wf = (float)w, Af = (float)Am;
            d0 = 1.0f/Af + wf; d1 = 1.0f + wf;
            s2[0] = (1.0f+wf)/d0; s2[1] = (wf-1.0f)/d0; s2[2]=0; s2[3]=(wf-1.0f/Af)/d0; s2[4]=0;
            s2[5] = (Af+wf)/d1;   s2[6] = (wf-Af)/d1;   s2[7]=0; s2[8]=(wf-1.0f)/d1;    s2[9]=0;
        }
        run4(s2, 2, out);
        printf("  f32 m=%d:       h[0]=%.9g(d=%+.2e) h[1]=%.9g(d=%+.2e) h[250]=%+.4e h[270]=%+.4e\n",
               m, out[0], out[0]-ref[0], out[1], out[1]-ref[1], out[250], out[270]);
    }
    return 0;
}
