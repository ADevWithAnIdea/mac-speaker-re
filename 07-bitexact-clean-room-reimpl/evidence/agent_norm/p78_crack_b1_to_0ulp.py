import array, ctypes, math, struct, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC = 1.0 / 65536.0
def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
def ulp(a, b):
    return abs(struct.unpack("i", struct.pack("f", a))[0] - struct.unpack("i", struct.pack("f", b))[0])

# Compile a tiny scratch C harness testing all micro-variants of Branch 1 + B-spline!
c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static float eval_bspline_f64(double L) {
    double T = -12.0, M = 8.0, U = 9.0, D = 10.0, h = 5.5;
    int k0 = (int)floor((L - T) / h);
    double val = 0.0;
    for (int k = k0 - 1; k <= k0 + 2; k++) {
        double Lk = T + (double)k * h;
        double pk;
        if (Lk <= T - (M + U)) pk = M;
        else if (Lk <= T) pk = -(M / (M + U)) * (Lk - T);
        else pk = -((fabs(T) - D) / fabs(T)) * (Lk - T);
        double a = fabs((L - Lk) / h);
        double w = (a < 1.0) ? ((2.0/3.0) - a*a + 0.5*a*a*a)
                 : ((a < 2.0) ? ((2.0-a)*(2.0-a)*(2.0-a)/6.0) : 0.0);
        val += pk * w;
    }
    return (float)pow(10.0, val / 20.0);
}

static float eval_bspline_f32(float L, int pow_mode) {
    float T = -12.0f, M = 8.0f, U = 9.0f, D = 10.0f, h = 5.5f;
    int k0 = (int)floorf((L - T) / h);
    float val = 0.0f;
    for (int k = k0 - 1; k <= k0 + 2; k++) {
        float Lk = T + (float)k * h;
        float pk;
        if (Lk <= T - (M + U)) pk = M;
        else if (Lk <= T) pk = -(M / (M + U)) * (Lk - T);
        else pk = -((fabsf(T) - D) / fabsf(T)) * (Lk - T);
        float a = fabsf((L - Lk) / h);
        float w = (a < 1.0f) ? ((2.0f/3.0f) - a*a + 0.5f*a*a*a)
                 : ((a < 2.0f) ? ((2.0f-a)*(2.0f-a)*(2.0f-a)/6.0f) : 0.0f);
        val += pk * w;
    }
    if (pow_mode == 0) return powf(10.0f, val / 20.0f);
    if (pow_mode == 1) return expf(val * 0.11512925464970229f);
    return (float)pow(10.0, (double)val / 20.0);
}

void test_bspline_u(const float *Ls, int n, int mode, float *out) {
    for (int i = 0; i < n; i++) {
        if (mode == 0) out[i] = eval_bspline_f64((double)Ls[i]);
        else if (mode == 1) out[i] = eval_bspline_f32(Ls[i], 0);
        else if (mode == 2) out[i] = eval_bspline_f32(Ls[i], 1);
        else if (mode == 3) out[i] = eval_bspline_f32(Ls[i], 2);
        else if (mode == 4) {
            /* exp(val * ln(10)/20) in double */
            double L = (double)Ls[i];
            double T = -12.0, M = 8.0, U = 9.0, D = 10.0, h = 5.5;
            int k0 = (int)floor((L - T) / h);
            double val = 0.0;
            for (int k = k0 - 1; k <= k0 + 2; k++) {
                double Lk = T + (double)k * h;
                double pk = (Lk <= T-(M+U)) ? M : (Lk <= T ? -(M/(M+U))*(Lk-T) : -((fabs(T)-D)/fabs(T))*(Lk-T));
                double a = fabs((L - Lk) / h);
                double w = (a < 1.0) ? ((2.0/3.0)-a*a+0.5*a*a*a) : ((a < 2.0) ? (2-a)*(2-a)*(2-a)/6.0 : 0.0);
                val += pk * w;
            }
            out[i] = (float)exp(val * 0.1151292546497022842);
        }
    }
}

void run_b1_variant(
    const float *xL, int n, int bs, int sc_hp,
    int sc_mode, /* 0=vDSP_biquad(f32c), 1=vDSP_biquad(f64c), 2=vDSP_biquadm(f32c), 3=vDSP_biquadm(f64c), 4=scalar_DF1_f32, 5=scalar_TDF2_f32, 6=scalar_DF2_f32 */
    int pf_mode, /* 0=f32(a*p+b*x), 1=f32_fma, 2=f32(p+b*(x-p)), 3=f32_expf_a, 4=f64_exp, 5=f32_a_from_f32_tau */
    int log_mode, /* 0=f64_log10, 1=f32_log10f, 2=f32_logf, 3=vDSP_vdbcon */
    int phase_mode, /* 0=(i&63)==0, 1=(i&63)==63, 2=(i&63)==1 */
    float *u_out /* per-chunk u */
) {
    double c[10];
    c[0] = 1.53512485958697; c[1] = -2.69169618940638; c[2] = 1.19839281085285;
    c[3] = -1.69065929318241; c[4] = 0.73248077421585;
    if (sc_hp) {
        double k = tan(M_PI * 80.0 / 48000.0);
        double nm = 1.0 / (1.0 + sqrt(2.0) * k + k * k);
        c[5] = nm; c[6] = -2.0 * nm; c[7] = nm;
        c[8] = 2.0 * (k * k - 1.0) * nm; c[9] = (1.0 - sqrt(2.0) * k + k * k) * nm;
    } else {
        c[5] = 1.0; c[6] = -2.0; c[7] = 1.0;
        c[8] = -1.99004745483398; c[9] = 0.99007225036621;
    }
    double cf[10];
    for (int j = 0; j < 10; j++) cf[j] = (double)(float)c[j];

    vDSP_biquad_Setup bq = NULL;
    vDSP_biquadm_Setup bqm = NULL;
    float dly[6] = {0};
    if (sc_mode == 0) bq = vDSP_biquad_CreateSetup(cf, 2);
    else if (sc_mode == 1) bq = vDSP_biquad_CreateSetup(c, 2);
    else if (sc_mode == 2) bqm = vDSP_biquadm_CreateSetup(cf, 2, 1);
    else if (sc_mode == 3) bqm = vDSP_biquadm_CreateSetup(c, 2, 1);

    float s1z1=0, s1z2=0, s2z1=0, s2z2=0;
    float s1x1=0, s1x2=0, s1y1=0, s1y2=0;
    float s2x1=0, s2x2=0, s2y1=0, s2y2=0;

    float a_pf_f = (float)exp(-1.0 / (48000.0 * 0.030));
    if (pf_mode == 3) a_pf_f = expf(-1.0f / (48000.0f * 0.030f));
    float b_pf_f = 1.0f - a_pf_f;
    if (pf_mode == 5) b_pf_f = (float)(1.0 - exp(-1.0 / (48000.0 * 0.030)));
    double a_pf_d = exp(-1.0 / (48000.0 * 0.030));
    double b_pf_d = 1.0 - a_pf_d;

    float pf_f = 0.0f;
    double pf_d = 0.0;
    double L_det1 = -18.0;
    float wL[512];
    int chunk = 0;
    uint64_t sidx = 0;

    for (int pos = 0; pos < n; pos += bs) {
        int m = (pos + bs <= n) ? bs : (n - pos);
        if (chunk == 1) {
            memset(dly, 0, sizeof(dly));
            if (bqm) vDSP_biquadm_ResetState(bqm);
            s1z1=s1z2=s2z1=s2z2=0; s1x1=s1x2=s1y1=s1y2=0; s2x1=s2x2=s2y1=s2y2=0;
        }
        if (sc_mode == 0 || sc_mode == 1) {
            vDSP_biquad(bq, dly, xL + pos, 1, wL, 1, (vDSP_Length)m);
        } else if (sc_mode == 2 || sc_mode == 3) {
            const float *in_p[1] = { xL + pos };
            float *out_p[1] = { wL };
            vDSP_biquadm(bqm, in_p, 1, out_p, 1, (vDSP_Length)m);
        } else if (sc_mode == 4) {
            float b0=cf[0],b1=cf[1],b2=cf[2],a1=cf[3],a2=cf[4];
            float B0=cf[5],B1=cf[6],B2=cf[7],A1=cf[8],A2=cf[9];
            for (int i = 0; i < m; i++) {
                float xi = xL[pos+i];
                float t = b0*xi + b1*s1x1 + b2*s1x2 - a1*s1y1 - a2*s1y2;
                s1x2=s1x1; s1x1=xi; s1y2=s1y1; s1y1=t;
                float y = B0*t + B1*s2x1 + B2*s2x2 - A1*s2y1 - A2*s2y2;
                s2x2=s2x1; s2x1=t; s2y2=s2y1; s2y1=y;
                wL[i] = y;
            }
        } else if (sc_mode == 5) {
            float b0=cf[0],b1=cf[1],b2=cf[2],a1=cf[3],a2=cf[4];
            float B0=cf[5],B1=cf[6],B2=cf[7],A1=cf[8],A2=cf[9];
            for (int i = 0; i < m; i++) {
                float xi = xL[pos+i];
                float t = b0*xi + s1z1; s1z1 = b1*xi - a1*t + s1z2; s1z2 = b2*xi - a2*t;
                float y = B0*t + s2z1;  s2z1 = B1*t  - A1*y + s2z2; s2z2 = B2*t  - A2*y;
                wL[i] = y;
            }
        } else if (sc_mode == 6) {
            float b0=cf[0],b1=cf[1],b2=cf[2],a1=cf[3],a2=cf[4];
            float B0=cf[5],B1=cf[6],B2=cf[7],A1=cf[8],A2=cf[9];
            for (int i = 0; i < m; i++) {
                float xi = xL[pos+i];
                float d1 = xi - a1*s1z1 - a2*s1z2;
                float t = b0*d1 + b1*s1z1 + b2*s1z2;
                s1z2 = s1z1; s1z1 = d1;
                float d2 = t - A1*s2z1 - A2*s2z2;
                float y = B0*d2 + B1*s2z1 + B2*s2z2;
                s2z2 = s2z1; s2z1 = d2;
                wL[i] = y;
            }
        }

        for (int i = 0; i < m; i++) {
            float w = wL[i];
            float p = w * w;
            if (pf_mode == 0 || pf_mode == 3 || pf_mode == 5) pf_f = a_pf_f * pf_f + b_pf_f * p;
            else if (pf_mode == 1) pf_f = fmaf(a_pf_f, pf_f, b_pf_f * p);
            else if (pf_mode == 2) pf_f = pf_f + b_pf_f * (p - pf_f);
            else if (pf_mode == 4) pf_d = a_pf_d * pf_d + b_pf_d * ((double)w * (double)w);

            int trig = (phase_mode == 0) ? ((sidx & 63ULL) == 0ULL)
                     : ((phase_mode == 1) ? ((sidx & 63ULL) == 63ULL) : ((sidx & 63ULL) == 1ULL));
            if (trig) {
                double pf_v = (pf_mode == 4) ? pf_d : (double)pf_f;
                double Lf8;
                if (log_mode == 0) Lf8 = 10.0 * log10(pf_v > 1e-12 ? pf_v : 1e-12) - 8.0;
                else if (log_mode == 1) Lf8 = (double)(10.0f * log10f(pf_f > 1e-12f ? pf_f : 1e-12f) - 8.0f);
                else if (log_mode == 2) Lf8 = (double)(4.342944819032518f * logf(pf_f > 1e-12f ? pf_f : 1e-12f) - 8.0f);
                else {
                    float zero_ref = 1.0f, tmp_in = pf_f > 1e-12f ? pf_f : 1e-12f, tmp_out = 0.0f;
                    vDSP_vdbcon(&tmp_in, 1, &zero_ref, &tmp_out, 1, 1, 0);
                    Lf8 = (double)(tmp_out - 8.0f);
                }
                if (Lf8 > L_det1) L_det1 = Lf8;
            }
            sidx++;
        }
        u_out[chunk] = eval_bspline_f64(L_det1);
        chunk++;
    }
    if (bq) vDSP_biquad_DestroySetup(bq);
    if (bqm) vDSP_biquadm_DestroySetup(bqm);
}
"""
c_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm/p78_helper.c"
so_path = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm/p78_helper.dylib"
open(c_path, "w").write(c_code)
subprocess.run(["clang", "-O2", "-shared", "-fPIC", c_path, "-framework", "Accelerate", "-lm", "-o", so_path], check=True)
lib = ctypes.CDLL(so_path)
lib.run_b1_variant.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_float)
]

# Get exact Oracle u[blk] for 1 kHz onset (bs=256, n=4096 -> 16 chunks) using exact smoother inversion on R=DC!
# Wait: at bs=256, g[256*b + 255] is 99.95% settled, and exact smoother inversion on R=DC with bs=256 gives exact u[b] to 0-1 ULP!
# Even better: feed u[b] through our exact 0-ULP 200Hz smoother or compare u directly using least-squares over all 256 samples of each chunk!
n = 4096
bs = 256
x = array.array("f", [0.0] * (2 * n))
xL = (ctypes.c_float * n)()
for i in range(n):
    v = f32(math.sin(2.0 * math.pi * 1000.0 * i / SR))
    x[2 * i] = v; x[2 * i + 1] = DC; xL[i] = v
yr = oracle.run_box("Norm", x, 2, block_size=bs)
# Extract exact u_ref[b] for b=1..15 from settled tail of each 256-sample chunk (samples 256*b+200..256*b+255)!
k200 = math.tan(math.pi * 200.0 / SR)
b0 = f32(k200 / (1.0 + k200)); a1 = f32((k200 - 1.0) / (1.0 + k200))
u_ref = []
for b in range(n // bs):
    if b == 0:
        u_ref.append(None); continue
    # Average (g[i] + a1*g[i-1]) / (2*b0) over last 100 samples of chunk b (reduces f32 quantization 10x -> sub-0.5 ULP!)
    vals = []
    for i in range(b * bs + 156, (b + 1) * bs):
        vals.append((yr[2*i+1]/DC + a1*(yr[2*(i-1)+1]/DC)) / (2.0 * b0))
    u_ref.append(f32(sum(vals) / len(vals)))

print("=== BRANCH 1 MICRO-VARIANT SWEEP ON 1 kHz 0 dBFS ONSET (bs=256, chunks 1..15) ===")
u_out = (ctypes.c_float * (n // bs))()
sc_names = ["vDSP_bq(f32c)", "vDSP_bq(f64c)", "vDSP_bqm(f32c)", "vDSP_bqm(f64c)", "scal_DF1_f32", "scal_TDF2_f32", "scal_DF2_f32"]
pf_names = ["a*p+b*x", "fmaf", "p+b*(x-p)", "expf_a", "f64_pf", "b_f64"]
log_names = ["f64_log10", "f32_log10f", "f32_logf", "vDSP_vdbcon"]

best = []
for sc_m in range(7):
    for pf_m in range(6):
        for lg_m in range(4):
            lib.run_b1_variant(xL, n, bs, 1, sc_m, pf_m, lg_m, 0, u_out)
            ulps = [ulp(u_ref[b], u_out[b]) for b in range(1, n // bs)]
            best.append((max(ulps), sum(ulps)/len(ulps), sc_names[sc_m], pf_names[pf_m], log_names[lg_m], ulps))
best.sort()
for mx, av, sn, pn, ln, ulps in best[:15]:
    print(f"  max={mx:2d} avg={av:4.1f} | {sn:15s} {pn:10s} {ln:12s} | ulps={ulps}")
