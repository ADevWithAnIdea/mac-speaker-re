import array, ctypes, math, struct, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC = 1.0 / 65536.0
def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
def ulp(a, b):
    return abs(struct.unpack("i", struct.pack("f", a))[0] - struct.unpack("i", struct.pack("f", b))[0])

c_code = r"""
#include <math.h>
#include <stdint.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} Bq3;

static void bq3_init(Bq3 *bq, float b0, float b1, float b2, float a1, float a2) {
    bq->b0=b0; bq->b1=b1; bq->b2=b2; bq->a1=a1; bq->a2=a2; bq->z1=0; bq->z2=0;
    double hd[8], C1d[8], C2d[8], z1d=0, z2d=0;
    for (int i=0;i<8;i++){
        double xi=(i==0)?1.0:0.0;
        double out=(double)b0*xi+z1d;
        z1d=(double)b1*xi-(double)a1*out+z2d;
        z2d=(double)b2*xi-(double)a2*out;
        hd[i]=out;
    }
    C1d[0]=1.0; C1d[1]=-(double)a1; C2d[0]=0.0; C2d[1]=1.0;
    for(int i=2;i<8;i++){
        C1d[i]=-(double)a1*C1d[i-1]-(double)a2*C1d[i-2];
        C2d[i]=-(double)a1*C2d[i-1]-(double)a2*C2d[i-2];
    }
    for(int i=0;i<8;i++){ bq->H[i]=(float)hd[i]; bq->C1[i]=(float)C1d[i]; bq->C2[i]=(float)C2d[i]; }
}

static void bq3_proc(Bq3 *bq, const float *x, float *y, int n) {
    float b0=bq->b0,b1=bq->b1,b2=bq->b2,a1=bq->a1,a2=bq->a2;
    float *H=bq->H, *C1=bq->C1, *C2=bq->C2;
    float z1=bq->z1, z2=bq->z2;
    int i=0;
    while(i+8<=n){
        const float *xb=x+i; float *yb=y+i;
        for(int k=0;k<4;k++){
            float acc=H[k]*xb[0];
            for(int j=1;j<=k;j++) acc=fmaf(H[k-j],xb[j],acc);
            acc=fmaf(C1[k],z1,acc); acc=fmaf(C2[k],z2,acc); yb[k]=acc;
        }
        for(int k=4;k<8;k++){
            float A=H[k]*xb[0];
            A=fmaf(H[k-1],xb[1],A); A=fmaf(H[k-2],xb[2],A); A=fmaf(H[k-3],xb[3],A); A=fmaf(C1[k],z1,A);
            float B=H[k-4]*xb[4]; B=fmaf(C2[k],z2,B);
            if(k>=5) B=fmaf(H[k-5],xb[5],B);
            if(k>=6) B=fmaf(H[k-6],xb[6],B);
            if(k>=7) B=fmaf(H[k-7],xb[7],B);
            yb[k]=A+B;
        }
        z1=fmaf(-a1,yb[7],fmaf(-a2,yb[6],fmaf(b1,xb[7],b2*xb[6])));
        z2=fmaf(-a2,yb[7],b2*xb[7]);
        i+=8;
    }
    while(i<n){
        float xi=x[i], out=fmaf(b0,xi,z1);
        z1=fmaf(b1,xi,fmaf(-a1,out,z2));
        z2=fmaf(b2,xi,-a2*out);
        y[i]=out; i++;
    }
    bq->z1=z1; bq->z2=z2;
}

static float eval_bspline(double L) {
    double T=-12.0, M=8.0, U=9.0, D=10.0, h=5.5;
    int k0=(int)floor((L-T)/h);
    double val=0.0;
    for(int k=k0-1;k<=k0+2;k++){
        double Lk=T+(double)k*h;
        double pk=(Lk<=T-(M+U))?M:(Lk<=T?-(M/(M+U))*(Lk-T):-((fabs(T)-D)/fabs(T))*(Lk-T));
        double a=fabs((L-Lk)/h);
        double w=(a<1.0)?((2.0/3.0)-a*a+0.5*a*a*a):((a<2.0)?(2-a)*(2-a)*(2-a)/6.0:0.0);
        val+=pk*w;
    }
    return (float)pow(10.0, val/20.0);
}

void run_3tier(const float *xL, int n, int bs, int sc_hp, int pf_3tier, int coeff_mode, float *u_out) {
    Bq3 sc1, sc2, pf_bq;
    /* coeff_mode: 0=BS1770 table + f64 tan, 1=BS1770 formula + f32 tanf, 2=BS1770 table + RBJ cos/sin */
    float b1_0=(float)1.53512485958697, b1_1=(float)-2.69169618940638, b1_2=(float)1.19839281085285;
    float a1_1=(float)-1.69065929318241, a1_2=(float)0.73248077421585;
    if (coeff_mode == 1) {
        double f0=1681.974450955533, G=3.999843853973347, Q=0.7071752369554196;
        double K=tan(M_PI*f0/48000.0), Vh=pow(10.0,G/20.0), Vb=pow(Vh,0.4996667741545416);
        double a0=1.0+K/Q+K*K;
        b1_0=(float)((Vh+Vb*K/Q+K*K)/a0); b1_1=(float)(2.0*(K*K-Vh)/a0); b1_2=(float)((Vh-Vb*K/Q+K*K)/a0);
        a1_1=(float)(2.0*(K*K-1.0)/a0); a1_2=(float)((1.0-K/Q+K*K)/a0);
    }
    float b2_0, b2_1, b2_2, a2_1, a2_2;
    if (sc_hp) {
        if (coeff_mode == 2) {
            double w0 = 2.0*M_PI*80.0/48000.0;
            double cw = cos(w0), sw = sin(w0), alpha = sw / sqrt(2.0);
            double a0 = 1.0 + alpha;
            b2_0=(float)((1.0+cw)*0.5/a0); b2_1=(float)(-(1.0+cw)/a0); b2_2=b2_0;
            a2_1=(float)(-2.0*cw/a0); a2_2=(float)((1.0-alpha)/a0);
        } else {
            double k = (coeff_mode==1) ? (double)tanf((float)M_PI*80.0f/48000.0f) : tan(M_PI*80.0/48000.0);
            double nm = 1.0 / (1.0 + sqrt(2.0)*k + k*k);
            b2_0=(float)nm; b2_1=(float)(-2.0*nm); b2_2=(float)nm;
            a2_1=(float)(2.0*(k*k-1.0)*nm); a2_2=(float)((1.0-sqrt(2.0)*k+k*k)*nm);
        }
    } else {
        b2_0=1.0f; b2_1=-2.0f; b2_2=1.0f;
        a2_1=(float)-1.99004745483398; a2_2=(float)0.99007225036621;
    }
    bq3_init(&sc1, b1_0, b1_1, b1_2, a1_1, a1_2);
    bq3_init(&sc2, b2_0, b2_1, b2_2, a2_1, a2_2);

    float a_pf = (float)exp(-1.0 / (48000.0 * 0.030));
    float b_pf = 1.0f - a_pf;
    bq3_init(&pf_bq, b_pf, 0.0f, 0.0f, -a_pf, 0.0f);

    float tL[512], wL[512], pL[512], pfL[512];
    float pf = 0.0f;
    double L_det1 = -18.0;
    int chunk = 0; uint64_t sidx = 0;
    for (int pos=0; pos<n; pos+=bs) {
        int m = (pos+bs<=n) ? bs : (n-pos);
        if (chunk == 1) { sc1.z1=sc1.z2=0; sc2.z1=sc2.z2=0; }
        bq3_proc(&sc1, xL+pos, tL, m);
        bq3_proc(&sc2, tL, wL, m);
        for (int i=0; i<m; i++) pL[i] = wL[i] * wL[i];
        if (pf_3tier == 1) {
            bq3_proc(&pf_bq, pL, pfL, m);
        } else {
            for (int i=0; i<m; i++) {
                pf = (pf_3tier == 2) ? fmaf(a_pf, pf, b_pf * pL[i]) : (a_pf * pf + b_pf * pL[i]);
                pfL[i] = pf;
            }
        }
        for (int i=0; i<m; i++) {
            if ((sidx & 63ULL) == 0ULL) {
                double Lf8 = 10.0 * log10((double)pfL[i] > 1e-12 ? (double)pfL[i] : 1e-12) - 8.0;
                if (Lf8 > L_det1) L_det1 = Lf8;
            }
            sidx++;
        }
        u_out[chunk] = eval_bspline(L_det1);
        chunk++;
    }
}
"""
c_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm/p80_helper.c"
so_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm/p80_helper.dylib"
open(c_path, "w").write(c_code)
subprocess.run(["clang", "-O2", "-shared", "-fPIC", c_path, "-lm", "-o", so_path], check=True)
lib = ctypes.CDLL(so_path)
lib.run_3tier.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]

n = 4096; bs = 256
x = array.array("f", [0.0]*(2*n))
xL = (ctypes.c_float * n)()
for i in range(n):
    v = f32(math.sin(2.0 * math.pi * 1000.0 * i / SR))
    x[2*i] = v; x[2*i+1] = DC; xL[i] = v

k200 = math.tan(math.pi * 200.0 / SR)
b0 = f32(k200 / (1.0 + k200)); a1 = f32((k200 - 1.0) / (1.0 + k200))
u_out = (ctypes.c_float * (n // bs))()

for sc_hp in [0, 1]:
    yr = oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 10, float(sc_hp))])
    u_ref = [None] + [f32(sum((yr[2*i+1]/DC + a1*(yr[2*(i-1)+1]/DC))/(2.0*b0) for i in range(b*bs+156, (b+1)*bs))/100.0) for b in range(1, n//bs)]
    print(f"\n=== 3-TIER TDF-II sc1/sc2 (sc_hp={sc_hp}) ===")
    for pf_m, pnm in [(0, "f32 a*p+b*x"), (1, "3-tier pf  "), (2, "f32 fmaf   ")]:
        for cm, cnm in [(0, "std_tan"), (1, "f32_tan"), (2, "RBJ_cos")]:
            lib.run_3tier(xL, n, bs, sc_hp, pf_m, cm, u_out)
            ulps = [ulp(u_ref[b], u_out[b]) for b in range(1, n//bs)]
            print(f"  {pnm} {cnm}: max={max(ulps):2d} avg={sum(ulps)/len(ulps):4.1f} | {ulps}")
