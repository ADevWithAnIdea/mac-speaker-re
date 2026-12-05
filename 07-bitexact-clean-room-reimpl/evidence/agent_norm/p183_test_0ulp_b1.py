import array, ctypes, math, struct, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"

code = r'''
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct { float b0,b1,b2,a1,a2; float H[8],C1[8],C2[8]; float z1,z2; } NBq;
static void nbq_init(NBq *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0=b0; bq->b1=b1; bq->b2=b2; bq->a1=a1; bq->a2=a2; bq->z1=0; bq->z2=0;
    double hd[8],C1d[8],C2d[8],z1d=0,z2d=0;
    for (int i=0;i<8;i++) {
        double xi=(i==0)?1.0:0.0, out=(double)b0*xi+z1d;
        z1d=(double)b1*xi-(double)a1*out+z2d; z2d=(double)b2*xi-(double)a2*out; hd[i]=out;
    }
    C1d[0]=1; C1d[1]=-(double)a1; C2d[0]=0; C2d[1]=1;
    for (int i=2;i<8;i++) { C1d[i]=-(double)a1*C1d[i-1]-(double)a2*C1d[i-2]; C2d[i]=-(double)a1*C2d[i-1]-(double)a2*C2d[i-2]; }
    for (int i=0;i<8;i++) { bq->H[i]=(float)hd[i]; bq->C1[i]=(float)C1d[i]; bq->C2[i]=(float)C2d[i]; }
}
static void nbq_proc(NBq *bq, const float *x, float *y, size_t n) {
    const float b0=bq->b0,b1=bq->b1,b2=bq->b2,a1=bq->a1,a2=bq->a2;
    const float *H=bq->H,*C1=bq->C1,*C2=bq->C2;
    float z1=bq->z1,z2=bq->z2; size_t i=0;
    while (i+8<=n) {
        const float *xb=x+i; float *yb=y+i;
        for (int k=0;k<4;k++) {
            float acc=H[k]*xb[0]; for(int j=1;j<=k;j++) acc=fmaf(H[k-j],xb[j],acc);
            yb[k]=fmaf(C2[k],z2,fmaf(C1[k],z1,acc));
        }
        for (int k=4;k<8;k++) {
            float A=fmaf(C1[k],z1,fmaf(H[k-3],xb[3],fmaf(H[k-2],xb[2],fmaf(H[k-1],xb[1],H[k]*xb[0]))));
            float B=fmaf(C2[k],z2,H[k-4]*xb[4]);
            if(k>=5) B=fmaf(H[k-5],xb[5],B);
            if(k>=6) B=fmaf(H[k-6],xb[6],B);
            if(k>=7) B=fmaf(H[k-7],xb[7],B);
            yb[k]=A+B;
        }
        z1=fmaf(-a1,yb[7],fmaf(-a2,yb[6],fmaf(b1,xb[7],b2*xb[6])));
        z2=fmaf(-a2,yb[7],b2*xb[7]); i+=8;
    }
    while (i+4<=n) {
        const float *xb=x+i; float *yb=y+i;
        for (int k=0;k<4;k++) {
            float acc=H[k]*xb[0]; for(int j=1;j<=k;j++) acc=fmaf(H[k-j],xb[j],acc);
            yb[k]=fmaf(C2[k],z2,fmaf(C1[k],z1,acc));
        }
        z1=fmaf(-a1,yb[3],fmaf(-a2,yb[2],fmaf(b1,xb[3],b2*xb[2])));
        z2=fmaf(-a2,yb[3],b2*xb[3]); i+=4;
    }
    while (i<n) {
        float xi=x[i], out=fmaf(b0,xi,z1);
        z1=fmaf(-a1,out,fmaf(b1,xi,z2)); z2=fmaf(b2,xi,-a2*out); y[i]=out; i++;
    }
    bq->z1=z1; bq->z2=z2;
}
static inline double bs3(double u){double a=fabs(u);if(a<1)return 2./3.-a*a+.5*a*a*a;if(a<2){double t=2-a;return t*t*t/6.;}return 0;}
static inline double pwl(double L){if(L<=-29)return 8;if(L<=-12)return -(8./17.)*(L+12);return -(2./12.)*(L+12);}
static double eval_bs(double L){int k0=(int)floor((L+12)/5.5);double v=0;for(int k=k0-1;k<=k0+2;k++){double Lk=-12+5.5*k;v+=pwl(Lk)*bs3((L-Lk)/5.5);}return v;}

void test_b1(const float *in2, float *out2, size_t n_frames, size_t bs, int filt_mode, int pf_mode, int math_mode) {
    const double sr = 48000.0;
    double sc[10];
    sc[0]=(double)(float)1.53512485958697; sc[1]=(double)(float)-2.69169618940638; sc[2]=(double)(float)1.19839281085285;
    sc[3]=(double)(float)-1.69065929318241; sc[4]=(double)(float)0.73248077421585;
    double k80=tan(M_PI*80.0/sr), n80=1.0/(1.0+sqrt(2.0)*k80+k80*k80);
    sc[5]=(double)(float)n80; sc[6]=(double)(float)(-2.0*n80); sc[7]=(double)(float)n80;
    sc[8]=(double)(float)(2.0*(k80*k80-1.0)*n80); sc[9]=(double)(float)((1.0-sqrt(2.0)*k80+k80*k80)*n80);
    if (filt_mode == 2) { /* double coeffs */
        sc[0]=1.53512485958697; sc[1]=-2.69169618940638; sc[2]=1.19839281085285;
        sc[3]=-1.69065929318241; sc[4]=0.73248077421585;
        sc[5]=n80; sc[6]=-2.0*n80; sc[7]=n80;
        sc[8]=2.0*(k80*k80-1.0)*n80; sc[9]=(1.0-sqrt(2.0)*k80+k80*k80)*n80;
    }
    vDSP_biquad_Setup vset = vDSP_biquad_CreateSetup(sc, 2);
    float vdel[2][6]; memset(vdel, 0, sizeof(vdel));
    NBq nb1[2], nb2[2];
    for (int ch=0;ch<2;ch++) {
        nbq_init(&nb1[ch], (float)sc[0],(float)sc[1],(float)sc[2],(float)sc[3],(float)sc[4]);
        nbq_init(&nb2[ch], (float)sc[5],(float)sc[6],(float)sc[7],(float)sc[8],(float)sc[9]);
    }
    double k200=tan(M_PI*200.0/sr);
    float b0_200=(float)(k200/(1.0+k200)), a1_200=(float)((k200-1.0)/(1.0+k200));
    NBq gbq; nbq_init(&gbq, b0_200, b0_200, 0, a1_200, 0);
    gbq.z1 = (float)pow(10.0, eval_bs(-18.0)/20.0) * (1.0f - b0_200);
    float dbuf[2*144]; memset(dbuf, 0, sizeof(dbuf)); size_t dpos=0;

    float a_pf = (float)exp(-1.0/(sr*0.030)), b_pf = 1.0f - a_pf;
    double a_pfd = exp(-1.0/(sr*0.030)), b_pfd = 1.0 - a_pfd;
    float p_fast = 0.0f; double p_fastd = 0.0;
    double L_det1 = -18.0;
    uint64_t sidx = 0, cidx = 0;
    float xL[512], xR[512], tL[512], tR[512], wL[512], wR[512], u_buf[512], g_buf[512];
    for (size_t pos=0; pos<n_frames; pos+=bs) {
        size_t n = (pos+bs<=n_frames)?bs:(n_frames-pos);
        for (size_t i=0;i<n;i++) { xL[i]=in2[2*(pos+i)]; xR[i]=in2[2*(pos+i)+1]; }
        if (cidx == 1) {
            memset(vdel, 0, sizeof(vdel));
            for (int ch=0;ch<2;ch++) { nb1[ch].z1=nb1[ch].z2=0; nb2[ch].z1=nb2[ch].z2=0; }
        }
        if (filt_mode == 1) {
            nbq_proc(&nb1[0], xL, tL, n); nbq_proc(&nb2[0], tL, wL, n);
            nbq_proc(&nb1[1], xR, tR, n); nbq_proc(&nb2[1], tR, wR, n);
        } else {
            vDSP_biquad(vset, vdel[0], xL, 1, wL, 1, n);
            vDSP_biquad(vset, vdel[1], xR, 1, wR, 1, n);
        }
        for (size_t i=0;i<n;i++) {
            float pf_in = wL[i]*wL[i] + wR[i]*wR[i];
            if (pf_mode == 0) p_fast = fmaf(a_pf, p_fast, b_pf * pf_in);
            else if (pf_mode == 1) p_fast = a_pf * p_fast + b_pf * pf_in;
            else if (pf_mode == 2) p_fast = p_fast + b_pf * (pf_in - p_fast);
            else if (pf_mode == 3) { p_fastd = a_pfd * p_fastd + b_pfd * ((double)wL[i]*wL[i] + (double)wR[i]*wR[i]); p_fast = (float)p_fastd; }
            if ((sidx & 63ULL) == 0ULL) {
                double pf = (pf_mode==3) ? p_fastd : (double)p_fast;
                double Lf8 = (math_mode==1) ? (double)(10.0f*log10f(p_fast>1e-12f?p_fast:1e-12f) - 8.0f)
                                            : (10.0*log10(pf>1e-12?pf:1e-12) - 8.0);
                if (Lf8 >= L_det1) L_det1 = Lf8;
            }
            sidx++;
        }
        cidx++;
        float u = (math_mode==2) ? powf(10.0f, (float)eval_bs(L_det1)/20.0f) : (float)pow(10.0, eval_bs(L_det1)/20.0);
        for (size_t i=0;i<n;i++) u_buf[i]=u;
        nbq_proc(&gbq, u_buf, g_buf, n);
        for (size_t i=0;i<n;i++) {
            size_t base=dpos*2; float dl=dbuf[base], dr=dbuf[base+1];
            dbuf[base]=xL[i]; dbuf[base+1]=xR[i]; dpos++; if(dpos==144)dpos=0;
            out2[2*(pos+i)]=dl*g_buf[i]; out2[2*(pos+i)+1]=dr*g_buf[i];
        }
    }
    vDSP_biquad_DestroySetup(vset);
}
'''
open(f"{SCR}/p183_b1.c", "w").write(code)
subprocess.check_call(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", f"{SCR}/p183_b1.c", "-o", f"{SCR}/p183_b1.dylib"])
lib = ctypes.CDLL(f"{SCR}/p183_b1.dylib")
lib.test_b1.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int]

def f32_ulp(a, b):
    ia = struct.unpack("<i", struct.pack("<f", float(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", float(b)))[0]
    if ia < 0: ia = 0x80000000 - ia
    if ib < 0: ib = 0x80000000 - ib
    return ia - ib

N = 40 * 512
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    v = math.sin(2.0*math.pi*1000.0*i/SR)
    x[2*i] = v; x[2*i+1] = v
yo = oracle.run_box("Norm", x, 2, block_size=512)

for fm, fname in [(0, "vDSP_f32c"), (1, "NBq_3tier"), (2, "vDSP_f64c")]:
    for pm, pname in [(0, "fmaf"), (1, "mul+add"), (2, "p+b(x-p)"), (3, "f64")]:
        for mm, mname in [(0, "f64m"), (1, "log10f"), (2, "powf")]:
            if fm != 0 and (pm > 0 or mm > 0): continue
            if pm != 0 and mm > 0: continue
            y = array.array("f", [0.0]*len(x))
            lib.test_b1(x.buffer_info()[0], y.buffer_info()[0], N, 512, fm, pm, mm)
            me = max(abs(a-b) for a, b in zip(y, yo))
            mu = max(abs(f32_ulp(a, b)) for a, b in zip(y, yo) if abs(b) > 1e-4)
            z = sum(1 for a, b in zip(y, yo) if a == b)
            print(f"  {fname:10s} {pname:8s} {mname:6s}: max_abs={me:.3e}  max_ulp={mu:3d}  exact={z}/{len(x)}")
