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

# 1. Exact Branch 1 release verification (with FIXED p_ss = 10^(1.0308/10)!)
print("=== 1. EXACT BRANCH 1 RELEASE (FIXED p_ss, T_warm = 0, 1, 2, 3, 5, 12 s) ===")
dt = 64.0 / SR
p_ss = 10.0 ** (1.0308 / 10.0) # 0.5 * |H(12k)|^2 = 1.2679 -> 10log10 = +1.0308 dB
for T_warm in (0.0, 1.0, 2.0, 3.0, 5.0, 12.0):
    n_w = int(round(T_warm * SR / 64)) * 64
    n_on = 9600
    n_off = 19200
    n = n_w + n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_w = 10.0 ** (-30.0 / 20.0)
    for i in range(n):
        a = a_w if i < n_w else (1.0 if i < n_w + n_on else 0.0)
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=64, L_init=-35.0)
    b0 = (n_w + n_on) // 64

    # Try exact sample-by-sample p_fast + 64-sample Branch 1 with candidate (tau_min, tau_init, T_ad, c_mode)
    # Wait: test tau_min = 0.0634 vs 1/(2*pi*2.5)=0.063662, and bilinear vs exp vs euler for c_rel!
    for label, tau_min, tau_init, T_ad, c_mode in [
        ("2.5Hz/0.25Hz/exp ", 1/(2*math.pi*2.5), 1000/(2*math.pi*2.5), 1/(2*math.pi*0.25), "exp"),
        ("2.5Hz/0.25Hz/bil ", 1/(2*math.pi*2.5), 1000/(2*math.pi*2.5), 1/(2*math.pi*0.25), "bil"),
        ("63.4ms/0.637/exp ", 0.06343, 63.43, 0.63662, "exp"),
    ]:
        a_ad = math.exp(-dt / T_ad)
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
                if c_mode == "exp":
                    c = 1.0 - math.exp(-dt / tau)
                else:
                    # 1st-order bilinear? Or 1-pole in fc?
                    c = dt / (tau + 0.5 * dt)
                L_d1 = L_d1 + c * (L_f1 - L_d1)
            if b0 + 35 <= b <= b0 + 160 and La[b] > -22.0:
                errs.append((b - b0, La[b], L_d1, La[b] - L_d1))
        max_e = max(abs(e[3]) for e in errs)
        print(f"  Tw={T_warm:4.1f}s [{label}]: max_err={max_e:.5f} dB | @40b:{errs[5][3]:+.5f} @60b:{errs[25][3]:+.5f} @100b:{errs[65][3]:+.5f} @140b:{errs[105][3]:+.5f}")

# 2. Exact Branch 2 release (cold T_warm=0 vs warm T_warm=8s, 0.70s @ 0dB -> 3.0s @ -40dB!)
# Notice 0.70s @ 0dB keeps Branch 3 LOW (~-10 dB) so we can see Branch 2 release cleanly from -3.97 down to -10!
print("\n=== 2. BRANCH 2 RELEASE (0.65s @ 0dB -> 3.0s @ -40dB, T_warm = 0 vs 8s) ===")
for T_warm in (0.0, 8.0):
    n_w = int(round(T_warm * SR / 512)) * 512
    n_on = 62 * 512   # 62 blocks = 0.661 s (above 49 blocks so Branch 2 reaches -3.97, below 80 blocks so Branch 3 stays low!)
    n_off = 3 * SR
    n = n_w + n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_q = 10.0 ** (-40.0 / 20.0)
    for i in range(n):
        a = 1.0 if (n_w <= i < n_w + n_on) else a_q
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-35.0)
    b_end = (n_w + n_on) // 512
    print(f"\n  --- Branch 2 release T_warm={T_warm:.1f}s (burst=62 blks, L[b_end]={La[b_end]:.5f}) ---")
    for rel in (0, 20, 30, 34, 35, 36, 37, 38, 39, 40, 42, 45, 50, 60, 80, 100, 150, 200, 250):
        b = b_end + rel
        if b < len(La):
            dL = (La[b] - La[b-1]) / (512.0 / SR)
            print(f"    b_end+{rel:3d} ({rel*512/SR*1000:6.1f}ms): L={La[b]:9.5f}  dL/dt={dL:+8.3f} dB/s")

# 3. Exact Branch 3 falling (3.0s @ 0dB -> 6.0s @ -15dB / -25dB / -35dB, bs=512)
print("\n=== 3. BRANCH 3 FALLING (3.0s @ 0dB -> 6.0s @ -15/-25/-35 dBFS, bs=512) ===")
for db_off in (-15.0, -25.0, -35.0):
    n_on = 3 * SR
    n_off = 6 * SR
    n = n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_off = 10.0 ** (db_off / 20.0)
    for i in range(n):
        a = 1.0 if i < n_on else a_off
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-35.0)
    b0_4k = n_on // 4096
    print(f"\n  --- 0 dB (3s) -> {db_off:.0f} dB (6s) ---")
    for k4k in (0, 1, 2, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50, 60, 69):
        b512 = (b0_4k + k4k) * 8
        if b512 < len(La):
            print(f"    +{k4k:2d} blk4k ({k4k*4096/SR:5.2f}s): L={La[b512]:10.5f}")
