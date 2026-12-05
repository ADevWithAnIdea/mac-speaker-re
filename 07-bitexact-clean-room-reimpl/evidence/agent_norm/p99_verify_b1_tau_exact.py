import array, ctypes, math, struct, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]

c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

void run_b1_v4(const float *in2, float *out_L, int n_frames, int bs, double L_init, int variant) {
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

    for (int pos = 0; pos < n_frames; pos += bs) {
        int n = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        for (int i = 0; i < n; i++) { xL[i] = in2[2*(pos+i)]; xR[i] = in2[2*(pos+i)+1]; }
        if (chunk == 1) { memset(d0, 0, sizeof(d0)); memset(d1, 0, sizeof(d1)); }
        vDSP_biquad(setup, d0, xL, 1, wL, 1, n);
        vDSP_biquad(setup, d1, xR, 1, wR, 1, n);

        int tau_done = 0;
        for (int i = 0; i < n; i++) {
            float pf_in = wL[i]*wL[i] + wR[i]*wR[i];
            p_fast = fmaf(a_pf, p_fast, b_pf * pf_in);
            if ((sidx & 63ULL) == 0ULL) {
                double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                double Lf8 = Lf1 - 7.0;
                if (variant == 1 && !tau_done && Lf8 > -70.0) {
                    double dt_t = (n >= 64 ? (double)n : 64.0) / sr;
                    tau = tau + (dt_t / 0.64) * (0.064 - tau);
                    tau_done = 1;
                }
                if (Lf8 >= L_det1) {
                    L_det1 = Lf8;
                } else if (Lf1 < L_det1) {
                    double dt_l = 64.0 / sr;
                    L_det1 += (1.0 - exp(-dt_l / tau)) * (Lf1 - L_det1);
                }
                if (variant == 2 && !tau_done && Lf8 > -70.0) {
                    double dt_t = (n >= 64 ? (double)n : 64.0) / sr;
                    tau = tau + (dt_t / 0.64) * (0.064 - tau);
                    tau_done = 1;
                }
            }
            sidx++;
        }
        for (int i = 0; i < n; i++) out_L[pos+i] = (float)L_det1;
        chunk++;
    }
    vDSP_biquad_DestroySetup(setup);
}
"""
scratch = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
cpath = f"{scratch}/p99_b1.c"
dpath = f"{scratch}/p99_b1.dylib"
with open(cpath, "w") as f: f.write(c_code)
subprocess.run(["clang", "-O2", "-shared", "-fPIC", cpath, "-framework", "Accelerate", "-lm", "-o", dpath], check=True)
lib = ctypes.CDLL(dpath)
lib.run_b1_v4.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int]

N = SR * 4
a0 = 1.0; a24 = 10.0**(-24.0/20.0)
xA = array.array("f", [0.0]*(2*N))
xB = array.array("f", [0.0]*(2*N))
for i in range(N):
    s = math.sin(2.0*math.pi*1000.0*i/SR)
    vA = s * (a0 if i < 5120 else a24)
    vB = s * a24
    xA[2*i] = vA; xA[2*i+1] = vA
    xB[2*i] = vB; xB[2*i+1] = vB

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
def get_L_at(x, y, sample_end):
    us = []
    for i in range(sample_end - 40, sample_end):
        x0 = x[2*(i-144)]; x1 = x[2*(i-1-144)]
        if abs(x0) > 1e-4 and abs(x1) > 1e-4:
            g0 = y[2*i]/x0; g1 = y[2*(i-1)]/x1
            us.append((g0 + a1*g1)/(2.0*b0))
    us.sort()
    return inv_curve(20.0*math.log10(us[len(us)//2]))

out_L = array.array("f", [0.0]*N)
out_ptr = ctypes.cast(out_L.buffer_info()[0], ctypes.POINTER(ctypes.c_float))

for label, x, p28, blks in [("SIG A (0->-24)", xA, -28.0, [10, 50, 100, 150, 200, 250, 300, 340]),
                            ("SIG B (const -24)", xB, -16.0, [60, 100, 140, 180, 220])]:
    print(f"\n=== {label} ===")
    in_ptr = ctypes.cast(x.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    for bs in [32, 64, 128, 256, 512]:
        yo = oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 28, p28)])
        ora = {b: get_L_at(x, yo, (b+1)*512) for b in blks}
        print(f"  bs={bs}:")
        for v in [1, 2]:
            lib.run_b1_v4(in_ptr, out_ptr, N, bs, p28, v)
            s = " ".join(f"b{b}:{out_L[(b+1)*512-1]-ora[b]:+.5f}" for b in blks)
            print(f"    v={v}: {s}")
