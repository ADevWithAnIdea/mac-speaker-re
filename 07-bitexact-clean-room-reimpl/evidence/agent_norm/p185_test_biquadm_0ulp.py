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

void test_bm(const float *in2, float *out2, size_t n_frames, size_t bs, int mode) {
    /* mode 0: biquadm f64 coeffs, S1 then S2
     * mode 1: biquadm f64 coeffs, S2 then S1
     * mode 2: biquadm f32 coeffs, S1 then S2
     * mode 3: biquadm f32 coeffs, S2 then S1
     * mode 4: biquadm f64 coeffs (BS.1770 analog formula for S1), S1 then S2
     * mode 5: biquad_D (double precision biquad!), S1 then S2
     */
    const double sr = 48000.0;
    double s1[5] = {1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585};
    if (mode == 4) {
        /* Exact ITU-R BS.1770-4 analog->bilinear derivation (f0=1681.974450955533, G=3.999843853973347, Q=0.7071752369554196) */
        double f0 = 1681.974450955533, G = 3.999843853973347, Q = 0.7071752369554196;
        double K = tan(M_PI * f0 / sr);
        double Vh = pow(10.0, G / 20.0), Vb = pow(Vh, 0.4996667741545416);
        double a0 = 1.0 + K / Q + K * K;
        s1[0] = (Vh + Vb * K / Q + K * K) / a0;
        s1[1] = 2.0 * (K * K - Vh) / a0;
        s1[2] = (Vh - Vb * K / Q + K * K) / a0;
        s1[3] = 2.0 * (K * K - 1.0) / a0;
        s1[4] = (1.0 - K / Q + K * K) / a0;
    }
    double k80 = tan(M_PI * 80.0 / sr), n80 = 1.0 / (1.0 + sqrt(2.0)*k80 + k80*k80);
    double s2[5] = {n80, -2.0*n80, n80, 2.0*(k80*k80 - 1.0)*n80, (1.0 - sqrt(2.0)*k80 + k80*k80)*n80};
    if (mode == 2 || mode == 3) {
        for (int i=0;i<5;i++) { s1[i]=(double)(float)s1[i]; s2[i]=(double)(float)s2[i]; }
    }
    double scm[20];
    double *first = (mode==1 || mode==3) ? s2 : s1;
    double *second = (mode==1 || mode==3) ? s1 : s2;
    for (int c=0; c<2; c++) {
        for (int k=0; k<5; k++) {
            scm[(0*2 + c)*5 + k] = first[k];
            scm[(1*2 + c)*5 + k] = second[k];
        }
    }
    vDSP_biquadm_Setup mset = vDSP_biquadm_CreateSetup(scm, 2, 2);
    double sc10[10]; memcpy(sc10, s1, 5*sizeof(double)); memcpy(sc10+5, s2, 5*sizeof(double));
    vDSP_biquad_SetupD dset = vDSP_biquad_CreateSetupD(sc10, 2);
    double ddel[2][6]; memset(ddel, 0, sizeof(ddel));

    double k200=tan(M_PI*200.0/sr);
    float b0_200=(float)(k200/(1.0+k200)), a1_200=(float)((k200-1.0)/(1.0+k200));
    NBq gbq; nbq_init(&gbq, b0_200, b0_200, 0, a1_200, 0);
    gbq.z1 = (float)pow(10.0, eval_bs(-18.0)/20.0) * (1.0f - b0_200);
    float dbuf[2*144]; memset(dbuf, 0, sizeof(dbuf)); size_t dpos=0;

    float a_pf = (float)exp(-1.0/(sr*0.030)), b_pf = 1.0f - a_pf;
    float p_fast = 0.0f; double L_det1 = -18.0;
    uint64_t sidx = 0, cidx = 0;
    float xL[512], xR[512], wL[512], wR[512], u_buf[512], g_buf[512];
    double dxL[512], dxR[512], dwL[512], dwR[512];
    for (size_t pos=0; pos<n_frames; pos+=bs) {
        size_t n = (pos+bs<=n_frames)?bs:(n_frames-pos);
        for (size_t i=0;i<n;i++) { xL[i]=in2[2*(pos+i)]; xR[i]=in2[2*(pos+i)+1]; dxL[i]=xL[i]; dxR[i]=xR[i]; }
        if (cidx == 1) { vDSP_biquadm_ResetState(mset); memset(ddel, 0, sizeof(ddel)); }
        if (mode == 5) {
            vDSP_biquadD(dset, ddel[0], dxL, 1, dwL, 1, n);
            vDSP_biquadD(dset, ddel[1], dxR, 1, dwR, 1, n);
            for (size_t i=0;i<n;i++) { wL[i]=(float)dwL[i]; wR[i]=(float)dwR[i]; }
        } else {
            const float *ins[2] = {xL, xR}; float *outs[2] = {wL, wR};
            vDSP_biquadm(mset, ins, 1, outs, 1, n);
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
    vDSP_biquadm_DestroySetup(mset);
    vDSP_biquad_DestroySetupD(dset);
}
'''
open(f"{SCR}/p185_bm.c", "w").write(code)
subprocess.check_call(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", f"{SCR}/p185_bm.c", "-o", f"{SCR}/p185_bm.dylib"])
lib = ctypes.CDLL(f"{SCR}/p185_bm.dylib")
lib.test_bm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]

def f32_ulp(a, b):
    ia = struct.unpack("<i", struct.pack("<f", float(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", float(b)))[0]
    if ia < 0: ia = 0x80000000 - ia
    if ib < 0: ib = 0x80000000 - ib
    return ia - ib

for freq in [1000, 80, 40]:
    N = 40 * 512
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        v = math.sin(2.0*math.pi*freq*i/SR)
        x[2*i] = v; x[2*i+1] = v
    yo = oracle.run_box("Norm", x, 2, block_size=512)
    print(f"=== freq={freq} Hz ===")
    for m, name in [(0,"biquadm_f64_S12"), (1,"biquadm_f64_S21"), (2,"biquadm_f32_S12"), (3,"biquadm_f32_S21"), (4,"biquadm_analog"), (5,"vDSP_biquadD")]:
        y = array.array("f", [0.0]*len(x))
        lib.test_bm(x.buffer_info()[0], y.buffer_info()[0], N, 512, m)
        me = max(abs(a-b) for a, b in zip(y, yo))
        mu = max(abs(f32_ulp(a, b)) for a, b in zip(y, yo) if abs(b) > 1e-4)
        z = sum(1 for a, b in zip(y, yo) if a == b)
        print(f"  {name:16s}: max_abs={me:.3e}  max_ulp={mu:4d}  exact={z:5d}/{len(x)}")
