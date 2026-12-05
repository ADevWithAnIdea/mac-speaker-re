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

void test_b1(const float *in2, float *out2, size_t n_frames, size_t bs, int mode) {
    /* mode 0: vDSP_biquad (2 sec), f32 RBJ HPF
     * mode 1: vDSP_biquadm (2 sec, 2 ch), f32 bilinear HPF
     * mode 2: NBq 3-tier TDF-II, Stage 2 BEFORE Stage 1!
     * mode 3: NBq 3-tier TDF-II, f32 tanf/sqrtf HPF
     * mode 4: vDSP_biquad (2 sec), Stage 2 BEFORE Stage 1!
     * mode 5: vDSP_biquad (2 sec), BS.1770 Stage1 + RLB + 80Hz HPF (3 sections!)
     * mode 6: vDSP_biquad (2 sec), f32 RBJ Q=0.70710678f
     * mode 7: vDSP_biquad (2 sec), exact BS.1770-4 analog->bilinear f64->f32
     */
    const double sr = 48000.0;
    double sc[15];
    int nsec = 2;
    /* Stage 1 BS.1770-4 high-shelf */
    double s1[5] = {
        (double)(float)1.53512485958697, (double)(float)-2.69169618940638, (double)(float)1.19839281085285,
        (double)(float)-1.69065929318241, (double)(float)0.73248077421585
    };
    double s2[5];
    if (mode == 0 || mode == 6) {
        /* RBJ cookbook HPF at 80 Hz */
        double w0 = 2.0 * M_PI * 80.0 / sr;
        double cw = cos(w0), alpha = sin(w0) / sqrt(2.0);
        double a0 = 1.0 + alpha;
        s2[0] = (double)(float)((1.0 + cw) / (2.0 * a0));
        s2[1] = (double)(float)(-(1.0 + cw) / a0);
        s2[2] = s2[0];
        s2[3] = (double)(float)((-2.0 * cw) / a0);
        s2[4] = (double)(float)((1.0 - alpha) / a0);
    } else if (mode == 3) {
        float k = tanf((float)M_PI * 80.0f / (float)sr);
        float n = 1.0f / (1.0f + sqrtf(2.0f) * k + k * k);
        s2[0] = n; s2[1] = -2.0f * n; s2[2] = n;
        s2[3] = 2.0f * (k * k - 1.0f) * n; s2[4] = (1.0f - sqrtf(2.0f) * k + k * k) * n;
    } else {
        double k = tan(M_PI * 80.0 / sr), n = 1.0 / (1.0 + sqrt(2.0)*k + k*k);
        s2[0]=(double)(float)n; s2[1]=(double)(float)(-2.0*n); s2[2]=(double)(float)n;
        s2[3]=(double)(float)(2.0*(k*k-1.0)*n); s2[4]=(double)(float)((1.0-sqrt(2.0)*k+k*k)*n);
    }
    if (mode == 4) { memcpy(sc, s2, 5*sizeof(double)); memcpy(sc+5, s1, 5*sizeof(double)); }
    else if (mode == 5) {
        nsec = 3;
        memcpy(sc, s1, 5*sizeof(double));
        double rlb[5] = {1.0, -2.0, 1.0, (double)(float)-1.99004745483398, (double)(float)0.99007225036621};
        memcpy(sc+5, rlb, 5*sizeof(double));
        memcpy(sc+10, s2, 5*sizeof(double));
    } else {
        memcpy(sc, s1, 5*sizeof(double)); memcpy(sc+5, s2, 5*sizeof(double));
    }

    vDSP_biquad_Setup vset = vDSP_biquad_CreateSetup(sc, nsec);
    float vdel[2][10]; memset(vdel, 0, sizeof(vdel));
    /* vDSP_biquadm setup */
    double scm[20];
    for (int s=0; s<2; s++) {
        for (int c=0; c<2; c++) {
            for (int k=0; k<5; k++) scm[(s*2 + c)*5 + k] = sc[s*5 + k];
        }
    }
    vDSP_biquadm_Setup mset = vDSP_biquadm_CreateSetup(scm, 2, 2);

    NBq nb1[2], nb2[2];
    for (int ch=0;ch<2;ch++) {
        if (mode == 2) {
            nbq_init(&nb1[ch], (float)s2[0],(float)s2[1],(float)s2[2],(float)s2[3],(float)s2[4]);
            nbq_init(&nb2[ch], (float)s1[0],(float)s1[1],(float)s1[2],(float)s1[3],(float)s1[4]);
        } else {
            nbq_init(&nb1[ch], (float)s1[0],(float)s1[1],(float)s1[2],(float)s1[3],(float)s1[4]);
            nbq_init(&nb2[ch], (float)s2[0],(float)s2[1],(float)s2[2],(float)s2[3],(float)s2[4]);
        }
    }
    double k200=tan(M_PI*200.0/sr);
    float b0_200=(float)(k200/(1.0+k200)), a1_200=(float)((k200-1.0)/(1.0+k200));
    NBq gbq; nbq_init(&gbq, b0_200, b0_200, 0, a1_200, 0);
    gbq.z1 = (float)pow(10.0, eval_bs(-18.0)/20.0) * (1.0f - b0_200);
    float dbuf[2*144]; memset(dbuf, 0, sizeof(dbuf)); size_t dpos=0;

    float a_pf = (float)exp(-1.0/(sr*0.030)), b_pf = 1.0f - a_pf;
    float p_fast = 0.0f; double L_det1 = -18.0;
    uint64_t sidx = 0, cidx = 0;
    float xL[512], xR[512], tL[512], tR[512], wL[512], wR[512], u_buf[512], g_buf[512];
    for (size_t pos=0; pos<n_frames; pos+=bs) {
        size_t n = (pos+bs<=n_frames)?bs:(n_frames-pos);
        for (size_t i=0;i<n;i++) { xL[i]=in2[2*(pos+i)]; xR[i]=in2[2*(pos+i)+1]; }
        if (cidx == 1) {
            memset(vdel, 0, sizeof(vdel));
            vDSP_biquadm_ResetState(mset);
            for (int ch=0;ch<2;ch++) { nb1[ch].z1=nb1[ch].z2=0; nb2[ch].z1=nb2[ch].z2=0; }
        }
        if (mode == 1) {
            const float *ins[2] = {xL, xR}; float *outs[2] = {wL, wR};
            vDSP_biquadm(mset, ins, 1, outs, 1, n);
        } else if (mode == 2 || mode == 3) {
            nbq_proc(&nb1[0], xL, tL, n); nbq_proc(&nb2[0], tL, wL, n);
            nbq_proc(&nb1[1], xR, tR, n); nbq_proc(&nb2[1], tR, wR, n);
        } else {
            vDSP_biquad(vset, vdel[0], xL, 1, wL, 1, n);
            vDSP_biquad(vset, vdel[1], xR, 1, wR, 1, n);
        }
        for (size_t i=0;i<n;i++) {
            float pf_in = wL[i]*wL[i] + wR[i]*wR[i];
            p_fast = fmaf(a_pf, p_fast, b_pf * pf_in);
            if ((sidx & 63ULL) == 0ULL) {
                double Lf8 = 10.0*log10((double)p_fast>1e-12?(double)p_fast:1e-12) - 8.0;
                if (Lf8 >= L_det1) L_det1 = Lf8;
            }
            sidx++;
        }
        cidx++;
        float u = (float)pow(10.0, eval_bs(L_det1)/20.0);
        for (size_t i=0;i<n;i++) u_buf[i]=u;
        nbq_proc(&gbq, u_buf, g_buf, n);
        for (size_t i=0;i<n;i++) {
            size_t base=dpos*2; float dl=dbuf[base], dr=dbuf[base+1];
            dbuf[base]=xL[i]; dbuf[base+1]=xR[i]; dpos++; if(dpos==144)dpos=0;
            out2[2*(pos+i)]=dl*g_buf[i]; out2[2*(pos+i)+1]=dr*g_buf[i];
        }
    }
    vDSP_biquad_DestroySetup(vset);
    vDSP_biquadm_DestroySetup(mset);
}
'''
open(f"{SCR}/p184_sc.c", "w").write(code)
subprocess.check_call(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", f"{SCR}/p184_sc.c", "-o", f"{SCR}/p184_sc.dylib"])
lib = ctypes.CDLL(f"{SCR}/p184_sc.dylib")
lib.test_b1.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]

def f32_ulp(a, b):
    ia = struct.unpack("<i", struct.pack("<f", float(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", float(b)))[0]
    if ia < 0: ia = 0x80000000 - ia
    if ib < 0: ib = 0x80000000 - ib
    return ia - ib

for freq in [1000, 80]:
    N = 40 * 512
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        v = math.sin(2.0*math.pi*freq*i/SR)
        x[2*i] = v; x[2*i+1] = v
    yo = oracle.run_box("Norm", x, 2, block_size=512)
    print(f"=== freq={freq} Hz (0 dBFS onset, bs=512) ===")
    for m, name in [(0,"vDSP_RBJ"), (1,"vDSP_biquadm"), (2,"NBq_S2first"), (3,"NBq_f32hp"), (4,"vDSP_S2first"), (5,"vDSP_3sec_RLB+80"), (7,"vDSP_base")]:
        y = array.array("f", [0.0]*len(x))
        lib.test_b1(x.buffer_info()[0], y.buffer_info()[0], N, 512, m)
        me = max(abs(a-b) for a, b in zip(y, yo))
        mu = max(abs(f32_ulp(a, b)) for a, b in zip(y, yo) if abs(b) > 1e-4)
        z = sum(1 for a, b in zip(y, yo) if a == b)
        print(f"  {name:18s}: max_abs={me:.3e}  max_ulp={mu:5d}  exact={z:5d}/{len(x)}")
