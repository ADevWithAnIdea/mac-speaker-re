#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>

static double g1[4096], g4[4096], g8[4096];
static void load_txt(const char *path, double *arr) { FILE *f=fopen(path,"r"); for(int i=0;i<4096;i++) fscanf(f,"%lf",&arr[i]); fclose(f); }

int main(void) {
    load_txt("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/lpg_clean_bs1.txt", g1);
    load_txt("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/lpg_clean_bs4.txt", g4);
    load_txt("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3/lpg_clean_bs8.txt", g8);

    double K = tan(M_PI * 19.982 / 48000.0), Q = 0.654, d = 1 + K/Q + K*K;
    double c[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/Q+K*K)/d};
    float target = powf(10.0f, -12.0f / 20.0f);

    int bss[3] = {1, 4, 8};
    double *refs[3] = {g1, g4, g8};
    double outs_sav[3][3072];
    for (int bi = 0; bi < 3; bi++) {
        int bs = bss[bi];
        vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
        float in[16], out[16]; const float *ins[1]={in}; float *outs[1]={out};
        for(int i=0;i<bs;i++) in[i]=1.0f;
        for(int b=0;b<4096/bs;b++) vDSP_biquadm(st,ins,1,outs,1,(vDSP_Length)bs);
        for(int i=0;i<bs;i++) in[i]=target;
        for(int pos=0;pos<3072;pos+=bs){
            vDSP_biquadm(st,ins,1,outs,1,(vDSP_Length)bs);
            for(int k=0;k<bs;k++) outs_sav[bi][pos+k]=out[k];
        }
        vDSP_biquadm_DestroySetup(st);
    }
    printf("   k |   bs1_mod  bs1_ora (  diff  ) |   bs4_mod  bs4_ora (  diff  ) |   bs8_mod  bs8_ora (  diff  )\n");
    int ks[] = {0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1280, 1536, 1833, 2048, 2560, 3000};
    for (int i = 0; i < 20; i++) {
        int k = ks[i];
        printf("%4d | %.7f %.7f (%+.6f) | %.7f %.7f (%+.6f) | %.7f %.7f (%+.6f)\n",
               k, outs_sav[0][k], g1[k], outs_sav[0][k]-g1[k],
               outs_sav[1][k], g4[k], outs_sav[1][k]-g4[k],
               outs_sav[2][k], g8[k], outs_sav[2][k]-g8[k]);
    }
    return 0;
}
