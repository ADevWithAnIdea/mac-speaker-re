"""p293: Model-free tau_obs(R) on BOTH -14->-28 (14 dB) AND -14->-20 (6 dB) to prove whether tau depends
only on R/cdf or also on dB spread, AND test W_gt==0 && W_lt>0 -> tau=2.0 + quadratic/power tau(R) & tau(cdf)!"""
import array
import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DT4K = 4096.0 / SR
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
SRC_C = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

def inv_curve_L(g_lin: float, T=-12.0, M=8.0, U=9.0, D=10.0, h=5.5) -> float:
    gdb = 20.0 * math.log10(max(g_lin, 1e-12))
    def pwl(L):
        if L <= T - (M + U): return M
        if L <= T: return -(M / (M + U)) * (L - T)
        return -((abs(T) - D) / abs(T)) * (L - T)
    def bs3(u):
        a = abs(u)
        if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
        if a < 2.0: t = 2.0 - a; return t*t*t/6.0
        return 0.0
    def f(L):
        k0 = int(math.floor((L - T) / h))
        return sum(pwl(T + k*h) * bs3((L - (T + k*h))/h) for k in range(k0-1, k0+3))
    lo, hi = -70.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def gain_L_by_block(y: array.array, x: array.array, bs: int) -> list[float]:
    n_blk = (len(x) // 2) // bs
    out = []
    for b in range(n_blk):
        s0 = max(144, b * bs + bs // 2)
        s1 = (b + 1) * bs
        num = den = 0.0
        for i in range(s0, s1):
            xl, xr = x[2 * (i - 144)], x[2 * (i - 144) + 1]
            yl, yr = y[2 * i], y[2 * i + 1]
            num += yl * xl + yr * xr
            den += xl * xl + xr * xr
        out.append(inv_curve_L(num / den) if den > 1e-14 else float("nan"))
    return out

def measure_tau_curve(step_db: float, n_on: int = 240, n2: int = 120):
    a14 = 10.0 ** (-14.0 / 20.0)
    a_lo = 10.0 ** ((-14.0 - step_db) / 20.0)
    n1 = n_on * 4096
    x = array.array("f", [0.0] * (2 * (n1 + n2 * 4096)))
    for i in range(n1 + n2 * 4096):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * (a14 if i < n1 else a_lo)
        x[2 * i] = s
        x[2 * i + 1] = s
    ref = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
    L = gain_L_by_block(ref, x, 512)
    L_hi = -14.0
    r_p = 10.0 ** (-step_db / 10.0)
    us = {}
    for dk in range(18, n2 - 2):
        q = 10.0 ** ((L[8*(n_on + dk)] - L_hi) / 10.0)
        if q > r_p + 1e-6:
            us[dk] = (1.0 - q) / (q - r_p)
    print(f"\n=== Model-free tau_obs(R) for -14 -> {-14-step_db:.0f} dBFS (step={step_db:.0f} dB, n_on={n_on}) ===")
    print(f"  {'dk':>4s} {'L_ref':>9s} {'R=u(dk)':>9s} {'cdf':>7s} {'W_hi':>8s} {'tau_obs':>8s}")
    for dk in range(24, n2 - 4):
        if dk-1 in us and dk in us and dk+1 in us:
            du_prev = us[dk] - us[dk - 1]
            du_curr = us[dk + 1] - us[dk]
            if du_curr > 0 and du_prev > 0:
                W_hi = 1.0 / du_curr
                dec = du_prev / du_curr
                tau_obs = -DT4K / math.log(dec) if 0.5 < dec < 0.99999 else float("nan")
                R = us[dk]
                cdf = R / (1.0 + R)
                if 0.7 <= R <= 5.0 and (dk % 2 == 0 or 1.0 <= R <= 4.0):
                    print(f"  {dk:4d} {L[8*(n_on+dk)]:9.5f} {R:9.5f} {cdf:7.4f} {W_hi:8.3f} {tau_obs:8.4f}")

measure_tau_curve(6.0, n_on=240, n2=120)
measure_tau_curve(10.0, n_on=240, n2=120)

# --- Test candidate tau(R) / tau(cdf) + W_gt==0->tau=2.0 on 4 B3 synthetics + 5 real tracks ---
def make_sine_seg(segs):
    tot = sum(n for n, _ in segs)
    x = array.array("f", [0.0] * (2 * tot))
    idx = 0
    for n, db in segs:
        amp = 10.0 ** (db / 20.0) if db > -200 else 0.0
        for _ in range(n):
            s = math.sin(2.0 * math.pi * 1000.0 * idx / SR) * amp
            x[2 * idx] = s
            x[2 * idx + 1] = s
            idx += 1
    return x

x_sd = make_sine_seg([(120 * 4096, -14.0), (120 * 4096, -34.0)])
x_rg = make_sine_seg([(47 * 4096, -14.0), (94 * 4096, -54.0)])
x_3l = make_sine_seg([(96 * 4096, -14.0), (48 * 4096, -20.0), (96 * 4096, -30.0)])
x_up = make_sine_seg([(120 * 4096, -28.0), (120 * 4096, -22.0)])
ref_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
ref_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
ref_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
ref_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
clip_data = []
for clip in clips:
    cd = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    clip_data.append((clip, oracle.read_f32(cd / "00_in.f32"), oracle.read_f32(cd / "01_Norm.f32")))

OLD_PGATE = """    /* 1.000 s relative-gate reference LPF directly on delayed p_m (initialized at 0.0) */
    st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;"""
GATED_PGATE = """    if (st->det3_k >= 4 && L_m > -70.0) {
        st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    }
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;"""

OLD_TAU = """        double tau = 5.0;
        if (Wgt > 1e-12) {
            double R = Wlt / Wgt;
            if (R >= 3.18) {
                tau = 2.0;
            } else if (R > 1.27) {
                tau = 5.0 - 3.0 * (R - 1.27) / (3.18 - 1.27);
            }
        }"""

base = SRC_C.replace(OLD_PGATE, GATED_PGATE)

tau_variants = [
    ("baseline R lin [1.27,3.18] Wgt==0->5", OLD_TAU),
    ("R lin [1.27,3.18] Wgt==0 && Wlt>0 -> 2", """        double tau = 5.0;
        if (Wgt <= 1e-12) {
            tau = (Wlt > 1e-12) ? 2.0 : 5.0;
        } else {
            double R = Wlt / Wgt;
            if (R >= 3.18) tau = 2.0;
            else if (R > 1.27) tau = 5.0 - 3.0 * (R - 1.27) / (3.18 - 1.27);
        }"""),
    ("cdf quad [0.50, 0.78] (5-3*u^2)", """        double tau = 5.0;
        if (Wlt + Wgt > 1e-12) {
            double cdf = Wlt / (Wlt + Wgt);
            if (cdf >= 0.78) tau = 2.0;
            else if (cdf > 0.50) {
                double u = (cdf - 0.50) / 0.28;
                tau = 5.0 - 3.0 * u * u;
            }
        }"""),
    ("cdf pow2.5 [0.50, 0.785]", """        double tau = 5.0;
        if (Wlt + Wgt > 1e-12) {
            double cdf = Wlt / (Wlt + Wgt);
            if (cdf >= 0.785) tau = 2.0;
            else if (cdf > 0.50) {
                double u = (cdf - 0.50) / 0.285;
                tau = 5.0 - 3.0 * pow(u, 2.5);
            }
        }"""),
    ("R pow1.5 [1.0, 3.60]", """        double tau = 5.0;
        if (Wgt <= 1e-12) {
            tau = (Wlt > 1e-12) ? 2.0 : 5.0;
        } else {
            double R = Wlt / Wgt;
            if (R >= 3.60) tau = 2.0;
            else if (R > 1.0) {
                double u = (R - 1.0) / 2.60;
                tau = 5.0 - 3.0 * pow(u, 1.5);
            }
        }"""),
    ("R pow1.5 [1.1, 3.55]", """        double tau = 5.0;
        if (Wgt <= 1e-12) {
            tau = (Wlt > 1e-12) ? 2.0 : 5.0;
        } else {
            double R = Wlt / Wgt;
            if (R >= 3.55) tau = 2.0;
            else if (R > 1.1) {
                double u = (R - 1.1) / 2.45;
                tau = 5.0 - 3.0 * pow(u, 1.5);
            }
        }"""),
    ("R quad [1.0, 3.60]", """        double tau = 5.0;
        if (Wgt <= 1e-12) {
            tau = (Wlt > 1e-12) ? 2.0 : 5.0;
        } else {
            double R = Wlt / Wgt;
            if (R >= 3.60) tau = 2.0;
            else if (R > 1.0) {
                double u = (R - 1.0) / 2.60;
                tau = 5.0 - 3.0 * u * u;
            }
        }"""),
    ("R lin [1.0, 3.60] (Wgt==0->2)", """        double tau = 5.0;
        if (Wgt <= 1e-12) {
            tau = (Wlt > 1e-12) ? 2.0 : 5.0;
        } else {
            double R = Wlt / Wgt;
            if (R >= 3.60) tau = 2.0;
            else if (R > 1.0) tau = 5.0 - 3.0 * (R - 1.0) / 2.60;
        }"""),
]

print("\n=== TAU(R) / W_gt==0 SWEEP ===")
for idx, (tag, tc) in enumerate(tau_variants):
    code = base.replace(OLD_TAU, tc)
    cpath = SCRATCH / f"tmp_293_{idx}.c"
    dpath = SCRATCH / f"tmp_293_{idx}.dylib"
    cpath.write_text(code)
    subprocess.run(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", str(cpath), "-o", str(dpath)], check=True)
    lib = ctypes.CDLL(str(dpath))
    lib.norm_create.restype = ctypes.c_void_p
    lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, ctypes.c_int]
    lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.norm_destroy.argtypes = [ctypes.c_void_p]
    def run_one(xin, p28=-18.0):
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
        out = array.array("f", [0.0] * len(xin))
        lib.norm_process_interleaved(st, xin.buffer_info()[0], out.buffer_info()[0], len(xin)//2, 512)
        lib.norm_destroy(st)
        return out
    s_sd = oracle.compare_f32(ref_sd, run_one(x_sd, -18.0))["snr_db"]
    s_rg = oracle.compare_f32(ref_rg, run_one(x_rg, -18.0))["snr_db"]
    s_3l = oracle.compare_f32(ref_3l, run_one(x_3l, -14.0))["snr_db"]
    s_up = oracle.compare_f32(ref_up, run_one(x_up, -28.0))["snr_db"]
    snrs = [oracle.compare_f32(ref, run_one(xin, -18.0))["snr_db"] for _, xin, ref in clip_data]
    print(f"  {tag:40s} | sd={s_sd:5.2f} rg={s_rg:5.2f} 3l={s_3l:5.2f} up={s_up:5.2f} | 5trk={sum(snrs)/5:5.2f} ({', '.join(f'{v:.1f}' for v in snrs)})")
    os.remove(cpath)
    os.remove(dpath)
