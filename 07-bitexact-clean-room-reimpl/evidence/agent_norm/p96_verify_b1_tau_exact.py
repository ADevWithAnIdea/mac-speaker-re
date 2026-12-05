import array, ctypes, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]

# Quick check of -12.000 knee
DC = 1.0 / 65536.0
x_dc = array.array("f", [DC]*(2*512))
print("=== 1. CHECK OTHER KNEE L=-12.000 ===")
for L in [-12.01, -12.001, -12.0, -11.999, -11.99, -17.501, -17.5, -17.499, -28.501, -28.5, -28.499]:
    y_o = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, L)])
    st = Stage01Norm(sample_rate=SR, exp_reset_lkfs=L)
    y_m = st.process_interleaved(x_dc, block_size=512)
    d511 = f2u(y_o[2*511]) - f2u(y_m[2*511])
    print(f"  L={L:8.3f}: d511={d511:+3d} ULP")

# Now test exact B1 tau1(t) update variants on 0 dBFS (5120) -> -24 dBFS AND const -24 dBFS!
# Extract exact p_fast using a tiny C snippet or simulate exact vDSP_biquad + fmaf in C?
# Wait: we can compile a quick scratch .dylib in scratch/agent_norm to test 8 B1 variants at C speed!
c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static inline double bspline3(double u) {
    double a = fabs(u);
    if (a < 1.0) return (2.0/3.0) - a*a + 0.5*a*a*a;
    if (a < 2.0) { double t = 2.0 - a; return (t*t*t)/6.0; }
    return 0.0;
}
static inline double pwl_gain(double L) {
    double T=-12.0, M=8.0, U=9.0, D=10.0;
    if (L <= T-(M+U)) return M;
    if (L <= T) return -(M/(M+U))*(L-T);
    return -((fabs(T)-D)/fabs(T))*(L-T);
}
static double eval_curve(double L) {
    double T=-12.0, h=5.5;
    int k0 = (int)floor((L-T)/h);
    double v = 0.0;
    for (int k = k0-1; k <= k0+2; k++) {
        double Lk = T + k*h;
        v += pwl_gain(Lk) * bspline3((L-Lk)/h);
    }
    return v;
}

void run_b1_variant(const float *in2, float *out_L, int n_frames, int bs, double L_init, int variant) {
    double sr = 48000.0;
    double sc[10];
    sc[0]=(float)1.53512485958697; sc[1]=(float)-2.69169618940638; sc[2]=(float)1.19839281085285;
    sc[3]=(float)-1.69065929318241; sc[4]=(float)0.73248077421585;
    double k = tan(M_PI * 80.0 / sr);
    double nm = 1.0 / (1.0 + sqrt(2.0)*k + k*k);
    sc[5]=(float)nm; sc[6]=(float)(-2.0*nm); sc[7]=(float)nm;
    sc[8]=(float)(2.0*(k*k-1.0)*nm); sc[9]=(float)((1.0-sqrt(2.0)*k+k*k)*nm);
    vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(sc, 2);
    float d0[6]={0}, d1[6]={0};
    float xL[512], xR[512], wL[512], wR[512];
    float a_pf = (float)exp(-1.0 / (sr * 0.030));
    float b_pf = 1.0f - a_pf;
    float p_fast = 0.0f;
    double L_det1 = L_init;
    double tau = 64.0;
    uint64_t sidx = 0;
    int chunk = 0;
    int hop_cnt = 0;

    for (int pos = 0; pos < n_frames; pos += bs) {
        int n = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        for (int i = 0; i < n; i++) { xL[i] = in2[2*(pos+i)]; xR[i] = in2[2*(pos+i)+1]; }
        if (chunk == 1) { memset(d0, 0, sizeof(d0)); memset(d1, 0, sizeof(d1)); }
        vDSP_biquad(setup, d0, xL, 1, wL, 1, n);
        vDSP_biquad(setup, d1, xR, 1, wR, 1, n);

        /* Variants:
         * 0: current (hop64 exp tau, hop64 exp L)
         * 1: chunk-rate (when hop_cnt >= 64) Euler tau + exp L at end of chunk (with sample_idx%64 L_f8?)
         * 2: tau updates ONCE per chunk (dt = max(n,64)/sr, at end of chunk or before hop64) with Euler, L updates at sidx%64==0
         * 3: tau updates at sidx%64==0 with Euler (dt=64/sr)
         * 4: tau updates ONCE per chunk BEFORE loop (if chunk>0, dt=n/sr) with Euler, L updates at sidx%64==0
         * 5: tau updates ONCE per chunk at sidx%64==0 (only ONCE per chunk, using dt = (n>=64 ? n : 64)/sr!) with Euler, L updates at sidx%64==0
         * 6: BOTH tau (Euler) and L (exp) update ONCE per chunk when hop_cnt >= 64, using p_fast at sidx%64==0 (or end of chunk)!
         * 7: BOTH tau (Euler) and L (Euler dt/tau) update ONCE per chunk when hop_cnt >= 64 (using p_fast at i==0 of chunk, or end)!
         */
        for (int i = 0; i < n; i++) {
            float pf_in = wL[i]*wL[i] + wR[i]*wR[i];
            p_fast = fmaf(a_pf, p_fast, b_pf * pf_in);

            if (variant == 0) {
                if ((sidx & 63ULL) == 0) {
                    double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                    double Lf8 = Lf1 - 7.0;
                    if (Lf8 > -70.0) { double a = exp(-64.0/(sr*0.64)); tau = a*tau + (1.0-a)*0.064; }
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-(64.0/sr)/tau)) * (Lf1 - L_det1);
                }
            } else if (variant == 1 || variant == 2) {
                if ((sidx & 63ULL) == 0) {
                    double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                    double Lf8 = Lf1 - 7.0;
                    if (variant == 1 && i == 0 && (n >= 64 || (sidx & 63ULL) == 0)) {
                        double dt_t = (n >= 64 ? (double)n : 64.0) / sr;
                        if (Lf8 > -70.0) tau = tau + (dt_t / 0.64) * (0.064 - tau);
                    }
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-(64.0/sr)/tau)) * (Lf1 - L_det1);
                }
            } else if (variant == 5) {
                /* Wait: what if tau updates ONLY at i == 0 (when n>=64) or at sidx%64==0, BEFORE L_det1, with 1/(1 + dt/0.64) vs (1 - dt/0.64)? */
                if ((sidx & 63ULL) == 0) {
                    double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                    double Lf8 = Lf1 - 7.0;
                    if (i == 0) {
                        double dt_t = (n >= 64 ? (double)n : 64.0) / sr;
                        if (Lf8 > -70.0) tau = tau + (dt_t / 0.64) * (0.064 - tau);
                    }
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) {
                        double dt_l = 64.0 / sr;
                        L_det1 += (dt_l / tau) * (Lf1 - L_det1);
                    }
                }
            } else if (variant == 6) {
                /* Only ONE B1 update per chunk when (sidx & 63)==0 AND i == n - 64 (last 64-aligned sample of chunk)! Wait: for n<64, sidx%64==0 */
                if ((sidx & 63ULL) == 0 && (n < 64 || i + 64 >= n)) {
                    double dt = (n >= 64 ? (double)n : 64.0) / sr;
                    double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                    double Lf8 = Lf1 - 7.0;
                    if (Lf8 > -70.0) tau = tau + (dt / 0.64) * (0.064 - tau);
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-dt / tau)) * (Lf1 - L_det1);
                }
            } else if (variant == 7) {
                /* Update at i == 0 of chunk (if (sidx & 63) == 0) with dt = max(n,64)/sr, Euler tau + Euler L! */
                if ((sidx & 63ULL) == 0 && (n < 64 || i == 0)) {
                    double dt = (n >= 64 ? (double)n : 64.0) / sr;
                    double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                    double Lf8 = Lf1 - 7.0;
                    if (Lf8 > -70.0) tau = tau + (dt / 0.64) * (0.064 - tau);
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) L_det1 += (dt / tau) * (Lf1 - L_det1);
                }
            } else if (variant == 8) {
                /* Update at i == n - 64 (last 64-aligned) with dt = max(n,64)/sr, Euler tau + Euler L (capped at 1) */
                if ((sidx & 63ULL) == 0 && (n < 64 || i + 64 >= n)) {
                    double dt = (n >= 64 ? (double)n : 64.0) / sr;
                    double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                    double Lf8 = Lf1 - 7.0;
                    if (Lf8 > -70.0) tau = tau + (dt / 0.64) * (0.064 - tau);
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) {
                        double c = dt / tau; if (c > 1.0) c = 1.0;
                        L_det1 += c * (Lf1 - L_det1);
                    }
                }
            } else if (variant == 9) {
                /* Same as 6, EXCEPT tau updates AFTER L_det1! */
                if ((sidx & 63ULL) == 0 && (n < 64 || i + 64 >= n)) {
                    double dt = (n >= 64 ? (double)n : 64.0) / sr;
                    double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                    double Lf8 = Lf1 - 7.0;
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-dt / tau)) * (Lf1 - L_det1);
                    if (Lf8 > -70.0) tau = tau + (dt / 0.64) * (0.064 - tau);
                }
            }
            sidx++;
        }
        if (variant == 2) {
            hop_cnt += n;
            if (hop_cnt >= 64) {
                double Lf8 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 8.0;
                double dt_t = (double)hop_cnt / sr;
                if (Lf8 > -70.0) tau = tau + (dt_t / 0.64) * (0.064 - tau);
                hop_cnt = 0;
            }
        }
        for (int i = 0; i < n; i++) out_L[pos+i] = (float)L_det1;
        chunk++;
    }
    vDSP_biquad_DestroySetup(setup);
}
"""
import subprocess, os
scratch = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
cpath = f"{scratch}/p96_b1.c"
dpath = f"{scratch}/p96_b1.dylib"
with open(cpath, "w") as f: f.write(c_code)
subprocess.run(["clang", "-O2", "-shared", "-fPIC", cpath, "-framework", "Accelerate", "-lm", "-o", dpath], check=True)
lib = ctypes.CDLL(dpath)
lib.run_b1_variant.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int]

N = SR * 4
a0 = 1.0; a24 = 10.0**(-24.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    amp = a0 if i < 5120 else a24
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x[2*i] = v; x[2*i+1] = v

def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(z):
        if z <= T - (M + U): return M
        if z <= T: return (-M / (M + U)) * (z - T)
        return (-(abs(T) - D) / abs(T)) * (z - T)
    u = (L - T) / 5.5; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*(k+1)) + w3*pwl(T+5.5*(k+2))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(58):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

k200 = math.tan(math.pi * 200.0 / SR)
b0 = f32(k200 / (1.0 + k200)); a1 = f32((k200 - 1.0) / (1.0 + k200))
def get_L_at(y, sample_end):
    us = []
    for i in range(sample_end - 40, sample_end):
        x0 = x[2*(i-144)]; x1 = x[2*(i-1-144)]
        if abs(x0) > 1e-4 and abs(x1) > 1e-4:
            g0 = y[2*i]/x0; g1 = y[2*(i-1)]/x1
            us.append((g0 + a1*g1)/(2.0*b0))
    us.sort()
    return inv_curve(20.0*math.log10(us[len(us)//2]))

bs_list = [32, 64, 128, 256, 512]
ora = {}
for bs in bs_list:
    yo = oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 28, -28.0)])
    ora[bs] = {b: get_L_at(yo, (b+1)*512) for b in [50, 100, 150, 200, 250, 300, 340]}

print("\n=== 2. MAX |dB ERR| ACROSS b=50..340 FOR EACH VARIANT x bs ===")
in_ptr = ctypes.cast(x.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
out_L = array.array("f", [0.0]*N)
out_ptr = ctypes.cast(out_L.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
for v in [0, 1, 2, 5, 6, 7, 8, 9]:
    row = f"  var={v}: "
    for bs in bs_list:
        lib.run_b1_variant(in_ptr, out_ptr, N, bs, -28.0, v)
        errs = [out_L[(b+1)*512 - 1] - ora[bs][b] for b in [50, 100, 150, 200, 250, 300, 340]]
        mx = max(abs(e) for e in errs)
        e300 = errs[5]
        row += f"bs{bs}={mx:.5f}({e300:+.4f})  "
    print(row)
