#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    /* First: why did 500 random 3-tap vectors have 32 ULPs in vDSP_conv(P=12)? Print one! */
    float H12[12] = {
        u2f(0xbc1335de), u2f(0x3c840e50), u2f(0xbcebf82b), u2f(0x3d5312e9),
        u2f(0xbde2c4e5), u2f(0x3f86b1e8), u2f(0x3e18377f), u2f(0xbd83c932),
        u2f(0x3d1335e6), u2f(0xbcae4566), u2f(0x3c42d65d), u2f(0x3af277fe)
    };
    uint32_t rng = 12345;
    for (int t = 0; t < 20; t++) {
        float a[3];
        for (int k = 0; k < 3; k++) { rng = rng * 1664525u + 1013904223u; a[k] = ((float)(rng >> 8) / 8388608.0f) - 1.0f; }
        float p1[560]={0}, p2[560]={0}, o1[512]={0}, o2[512]={0};
        p1[11+205-4]=a[0]; p1[11+205-5]=a[1]; p1[11+205-6]=a[2];
        p2[11+212-4]=a[0]; p2[11+212-5]=a[1]; p2[11+212-6]=a[2];
        vDSP_conv(p1, 1, H12+11, -1, o1, 1, 512, 12);
        vDSP_conv(p2, 1, H12+11, -1, o2, 1, 512, 12);
        int d = (int)f2u(o2[212]) - (int)f2u(o1[205]);
        if (d != 0) {
            printf("rand t=%2d: a=(%.4f,%.4f,%.4f) o205=%.9f(%08x) o212=%.9f(%08x) d=%+d\n",
                   t, a[0], a[1], a[2], o1[205], f2u(o1[205]), o2[212], f2u(o2[212]), d);
        }
    }

    /* Now test x37 3-tap {4,5,6} with ALL combinations of:
     * - F_stride = -1 vs +1
     * - P = 12, 16, 24, 48
     * - N = 512, 513..527
     * - 4x interleaved / 2-stage 2x->2x?
     * Wait: ALSO test vDSP_conv when x37 3-tap is at pos = 205..220 with BOTH H12 AND H12_rev (p78!) */
    FILE *f = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tp_batch_p18.bin", "rb");
    float buf13[13]; fseek(f, 37 * 52, SEEK_SET); fread(buf13, 4, 13, f); fclose(f);
    float x4 = buf13[4], x5 = buf13[5], x6 = buf13[6];

    /* WAIT A SECOND!! What if x37 3-tap {4,5,6} HAS A NONZERO DIFF when H12[4,5,6] changes by +-1 ULP, OR when we check
     * ALL 16 positions pos=205..220 for P=12..24 with F=-1 AND F=+1?! */
    printf("\nChecking x37 3-tap {4,5,6} across pos=205..220 (F=-1 and F=+1, P=12..20, N=512..527):\n");
    for (int fstr = -1; fstr <= 1; fstr += 2) {
      for (int P = 12; P <= 16; P++) {
        for (int lz = 0; lz <= P - 12; lz++) {
          float Hp[32]={0}, Hrev[32]={0};
          for (int m=0;m<12;m++) Hp[lz+m] = H12[m];
          for (int m=0;m<P;m++) Hrev[m] = Hp[P-1-m];
          uint32_t vals[16];
          int any = 0;
          for (int d=0;d<16;d++) {
              float pad[560]={0}, out[512]={0};
              int pos = 205 + d;
              pad[(P-1)+pos-(lz+4)]=x4; pad[(P-1)+pos-(lz+5)]=x5; pad[(P-1)+pos-(lz+6)]=x6;
              if (fstr==-1) vDSP_conv(pad,1,Hp+P-1,-1,out,1,512,(vDSP_Length)P);
              else vDSP_conv(pad,1,Hrev,+1,out,1,512,(vDSP_Length)P);
              vals[d] = f2u(out[pos]);
              if (d>0 && vals[d]!=vals[0]) any = 1;
          }
          if (any) {
              printf("  HIT fstr=%+d P=%d lz=%d: ", fstr, P, lz);
              for (int d=0;d<16;d++) printf("%x", vals[d]&0xf);
              printf("\n");
          }
        }
      }
    }

    /* WAIT A SECOND!! Check vDSP_conv when the filter is 48-tap (NOT zero-stuffed at 4x, wait: what if pad IS 4x zero-stuffed?)
     * No, we checked 4x zero-stuffed and it had period 4!
     * WAIT: WHAT IF THE INPUT BUFFER IS STEREO INTERLEAVED (A_stride = 2)??!! */
    printf("\nChecking STEREO INTERLEAVED (A_stride=2, C_stride=1 or 2) on x37 3-tap AND x37 full!\n");
    for (int fstr = -1; fstr <= 1; fstr += 2) {
      for (int astr = 1; astr <= 2; astr++) {
        for (int cstr = 1; cstr <= 2; cstr++) {
          float Hrev[12]; for (int m=0;m<12;m++) Hrev[m]=H12[11-m];
          uint32_t v3[16], vf[16];
          for (int d=0;d<16;d++) {
              float pad[1200]={0}, out[1200]={0};
              int pos = 205 + d;
              pad[(11+pos-4)*astr]=x4; pad[(11+pos-5)*astr]=x5; pad[(11+pos-6)*astr]=x6;
              if (fstr==-1) vDSP_conv(pad,astr,H12+11,-1,out,cstr,512,12);
              else vDSP_conv(pad,astr,Hrev,+1,out,cstr,512,12);
              v3[d] = f2u(out[pos*cstr]);
              memset(pad,0,sizeof(pad));
              for (int m=0;m<12;m++) pad[(11+pos-m)*astr] = buf13[m];
              if (fstr==-1) vDSP_conv(pad,astr,H12+11,-1,out,cstr,512,12);
              else vDSP_conv(pad,astr,Hrev,+1,out,cstr,512,12);
              vf[d] = f2u(out[pos*cstr]);
          }
          printf("  f=%+d a=%d c=%d | 3tap: ", fstr, astr, cstr);
          for (int d=0;d<16;d++) printf("%x", v3[d]&0xf);
          printf(" | full: ");
          for (int d=0;d<16;d++) printf("%x", vf[d]&0xf);
          printf("\n");
        }
      }
    }
    return 0;
}
