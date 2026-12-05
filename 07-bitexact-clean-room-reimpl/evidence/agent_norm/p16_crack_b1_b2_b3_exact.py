import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC_PROBE = 1.0 / 65536.0
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = struct.unpack("f", struct.pack("f", k200 / (1.0 + k200)))[0]
a1_200 = struct.unpack("f", struct.pack("f", (k200 - 1.0) / (1.0 + k200)))[0]

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0 / 3.0) - a * a + 0.5 * a * a * a
    elif a < 2.0: t = 2.0 - a; return (t * t * t) / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_curve(L):
    k0 = math.floor((L + 12.0) / 5.5)
    return sum(pwl_gain(-12.0 + k * 5.5) * bspline3((L - (-12.0 + k * 5.5)) / 5.5) for k in range(k0 - 1, k0 + 3))

def inv_curve(gdb):
    lo, hi = -45.0, 20.0
    if gdb >= 8.0 - 1e-12: return -45.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def run_L(x, bs=512, L_init=-35.0, extra_ov=None):
    ov = [("Norm", 6, 0.0), ("Norm", 10, 0.0), ("Norm", 28, L_init)]
    if extra_ov:
        ov.extend(extra_ov)
    ref = oracle.run_box("Norm", x, 2, block_size=bs, overrides=ov)
    n = len(x) // 2
    L_arr = []
    for b in range(n // bs):
        i0 = b * bs
        g1 = ref[2 * (i0 + bs - 1) + 1] / DC_PROBE
        g2 = ref[2 * (i0 + bs - 2) + 1] / DC_PROBE
        u = (g1 + a1_200 * g2) / (2.0 * b0_200)
        L_arr.append(inv_curve(20.0 * math.log10(u)))
    return L_arr

# 1. Test exact Branch 1 release model (tau: 1/(2pi*0.0025) -> 1/(2pi*2.5) with fc=0.25Hz)
# against Oracle on T_warm = 0, 2, 12 s!
print("=== 1. TEST EXACT BRANCH 1 RELEASE FORMULA (tau_init=63.662, tau_min=0.063662, T_adapt=0.63662) ===")
dt = 64.0 / SR
for T_warm in (0.0, 2.0, 12.0):
    n_w = int(round(T_warm * SR / 64)) * 64
    n_on = 9600
    n_off = 19200 # 0.4 s = 300 blks
    n = n_w + n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_w = 10.0 ** (-30.0 / 20.0)
    for i in range(n):
        a = a_w if i < n_w else (1.0 if i < n_w + n_on else 0.0)
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=64, L_init=-35.0)
    b0 = (n_w + n_on) // 64

    # Simulate exact sample-by-sample p_fast + 64-sample Branch 1!
    # Wait: test both c_rel = 1 - exp(-dt/tau) and c_rel = dt / (tau + dt)
    for mode in ("exp", "euler"):
        tau_min = 1.0 / (2.0 * math.pi * 2.5)
        tau_init = 1000.0 * tau_min
        T_ad = 1.0 / (2.0 * math.pi * 0.25)
        a_ad = math.exp(-dt / T_ad) if mode == "exp" else (1.0 / (1.0 + dt / T_ad))
        # Fast simulation of 12 kHz steady power (p_ss = 0.5 * 10^(1.0308/10))
        p_ss = 0.5 * (10.0 ** (1.0308 / 10.0))
        a_pf = math.exp(-64.0 / (SR * 0.030))
        pf = 0.0
        L_d1 = -35.0
        tau = tau_init
        errs = []
        for b in range(n // 64):
            if b * 64 < n_w: p_in = p_ss * (a_w ** 2)
            elif b * 64 < n_w + n_on: p_in = p_ss
            else: p_in = 0.0
            pf = a_pf * pf + (1.0 - a_pf) * p_in
            L_f1 = 10.0 * math.log10(max(pf, 1e-12)) - 1.0
            L_f8 = L_f1 - 7.0
            if L_f8 > -70.0:
                tau = a_ad * tau + (1.0 - a_ad) * tau_min
            if L_f8 >= L_d1:
                L_d1 = L_f8
            elif L_f1 < L_d1:
                c = (1.0 - math.exp(-dt / tau)) if mode == "exp" else (dt / (tau + dt))
                L_d1 = L_d1 + c * (L_f1 - L_d1)
            if b0 + 35 <= b <= b0 + 160 and La[b] > -22.0:
                errs.append((b - b0, La[b], L_d1, La[b] - L_d1))
        max_e = max(abs(e[3]) for e in errs)
        print(f"  T_warm={T_warm:4.1f}s [{mode:5s}]: max_err={max_e:.5f} dB | @40b:{errs[5][3]:+.5f} @60b:{errs[25][3]:+.5f} @100b:{errs[65][3]:+.5f} @140b:{errs[105][3]:+.5f}")

# 2. Branch 3 L_init sweep on 0 dBFS 12 kHz (L_init = -40, -35, -30, -25, -22, -20, -18, -15, -12, -10)
print("\n=== 2. BRANCH 3 L_init SWEEP ON 0 dBFS 12 kHz (blk4096 = 8, 10, 12, 15, 20, 25, 30) ===")
n = 4 * SR
x = array.array("f", [0.0] * (2 * n))
for i in range(n):
    x[2 * i] = math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
for Li in (-40.0, -35.0, -30.0, -25.0, -22.0, -20.0, -18.0, -15.0, -12.0, -10.0, -6.0):
    La = run_L(x, bs=512, L_init=Li)
    vals = [f"b{k:2d}:{La[k*8]:8.4f}" for k in (10, 12, 15, 20, 25, 30, 35)]
    print(f"  Li={Li:5.1f}: " + " ".join(vals))

# 3. Branch 2 exact release! Warm up 8s @ -30 dBFS, then 0.8s @ 0 dBFS (triggers Branch 2 = -3.97!), then drop to -30 dBFS!
print("\n=== 3. BRANCH 2 RELEASE (8s @ -30dB -> 0.8s @ 0dB -> 2s @ -30dB, bs=512) ===")
n_w = 8 * SR
n_on = int(round(0.8 * SR / 512)) * 512  # 75 blks of 512
n_off = 2 * SR
n = n_w + n_on + n_off
x = array.array("f", [0.0] * (2 * n))
a_w = 10.0 ** (-30.0 / 20.0)
for i in range(n):
    a = 1.0 if (n_w <= i < n_w + n_on) else a_w
    x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
La = run_L(x, bs=512, L_init=-35.0)
b_start = n_w // 512
b_end = (n_w + n_on) // 512
print(f"  Burst starts at blk512={b_start}, ends at blk512={b_end} (len={b_end-b_start} blks)")
for rel in (-2, 0, 10, 20, 30, 40, 45, 48, 49, 50, 52, 55, 60, 70, 80, 100, 120):
    b = b_end + rel
    if b < len(La):
        print(f"    b_end+{rel:3d} ({rel*512/SR*1000:6.1f}ms): L={La[b]:10.5f}")
