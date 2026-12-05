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

def run_L(x, bs=512, L_init=-35.0, sc_hp=0):
    ov = [("Norm", 6, 0.0), ("Norm", 10, float(sc_hp)), ("Norm", 28, L_init)]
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

# 1. Nail Branch 1 release to < 0.0005 dB at Tw = 0, 2, 12 s!
print("=== 1. NAIL BRANCH 1 RELEASE (bilinear / 48kHz / exact tau_min & T_ad) ===")
for T_warm in (0.0, 2.0, 12.0):
    n_w = int(round(T_warm * SR / 64)) * 64
    n_on = 9600
    n_off = 12800
    n = n_w + n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    xL = []
    a_w = 10.0 ** (-30.0 / 20.0)
    for i in range(n):
        a = a_w if i < n_w else (1.0 if i < n_w + n_on else 0.0)
        s = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i] = s
        x[2 * i + 1] = DC_PROBE
        xL.append(s)
    La = run_L(x, bs=64, L_init=-35.0, sc_hp=0)
    b0 = (n_w + n_on) // 64

    # Precompute exact pf[i]
    b1_0, b1_1, b1_2 = 1.53512485958697, -2.69169618940638, 1.19839281085285
    a1_1, a1_2 = -1.69065929318241, 0.73248077421585
    b2_0, b2_1, b2_2 = 1.0, -2.0, 1.0
    a2_1, a2_2 = -1.99004745483398, 0.99007225036621
    z1_1 = z1_2 = z2_1 = z2_2 = 0.0
    a_pf = math.exp(-1.0 / (SR * 0.030))
    pf = 0.0
    pf64 = []
    for i in range(n):
        if i == 64:
            z1_1 = z1_2 = z2_1 = z2_2 = 0.0
        xi = xL[i]
        t = b1_0 * xi + z1_1; z1_1 = b1_1 * xi - a1_1 * t + z1_2; z1_2 = b1_2 * xi - a1_2 * t
        w = b2_0 * t + z2_1; z2_1 = b2_1 * t - a2_1 * w + z2_2; z2_2 = b2_2 * t - a2_2 * w
        pf = a_pf * pf + (1.0 - a_pf) * (w * w)
        if (i % 64) == 0:
            pf64.append(pf)

    dt = 64.0 / SR
    for name, mode in [
        ("exp_cur_tau", "exp"),
        ("bil_trap_fc", "bil"),
        ("exp_64ms   ", "64ms"),
        ("exp_prev_Lf", "prev"),
        ("sbs_64sub  ", "sub"),
    ]:
        tau_min = 0.064 if mode == "64ms" else 1.0 / (2.0 * math.pi * 2.5)
        tau_init = 1000.0 * tau_min
        T_ad = 0.64 if mode == "64ms" else 1.0 / (2.0 * math.pi * 0.25)
        a_ad = math.exp(-dt / T_ad)
        L_d1 = -35.0
        tau = tau_init
        prev_Lf1 = -121.0
        Lm = []
        for b, pfv in enumerate(pf64):
            L_f1 = 10.0 * math.log10(max(pfv, 1e-12)) - 1.0
            L_f8 = L_f1 - 7.0
            if L_f8 > -70.0:
                tau = a_ad * tau + (1.0 - a_ad) * tau_min
            if L_f8 >= L_d1:
                L_d1 = L_f8
            elif L_f1 < L_d1:
                if mode == "exp" or mode == "64ms":
                    c = 1.0 - math.exp(-dt / tau)
                    L_d1 += c * (L_f1 - L_d1)
                elif mode == "bil":
                    # 1st-order bilinear LPF on L_f1 with fc = 1/(2*pi*tau)
                    fc = 1.0 / (2.0 * math.pi * tau)
                    k = math.tan(math.pi * fc * dt)
                    c = 2.0 * k / (1.0 + k)
                    L_d1 += c * (0.5 * (L_f1 + prev_Lf1) - L_d1)
                elif mode == "prev":
                    c = 1.0 - math.exp(-dt / tau)
                    L_d1 += c * (prev_Lf1 - L_d1)
                elif mode == "sub":
                    # Interpolate L_f1 over 64 sub-steps
                    c1 = 1.0 - math.exp(-(1.0 / SR) / tau)
                    for s in range(1, 65):
                        lf_s = prev_Lf1 + (s / 64.0) * (L_f1 - prev_Lf1)
                        if lf_s < L_d1:
                            L_d1 += c1 * (lf_s - L_d1)
            prev_Lf1 = L_f1
            Lm.append(L_d1)
        errs = [(b - b0, La[b] - Lm[b]) for b in range(b0 + 35, b0 + 160) if La[b] > -22.0]
        max_e = max(abs(e[1]) for e in errs)
        print(f"  Tw={T_warm:4.1f}s [{name}]: max={max_e:.5f} | @40b:{errs[5][1]:+.5f} @60b:{errs[25][1]:+.5f} @100b:{errs[65][1]:+.5f} @140b:{errs[105][1]:+.5f}")

# 2. Branch 3 FALLING: exact block-by-block around plunge for 1s, 3s, 6s @ 0dB -> -15, -25, -35 dB!
print("\n=== 2. BRANCH 3 FALLING: 1s vs 3s vs 6s @ 0dB -> -25 dB (find exact plunge block!) ===")
for dur_on in (1.0, 3.0, 6.0):
    n_on = int(round(dur_on * SR / 4096)) * 4096
    n_off = 5 * SR
    n = n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_off = 10.0 ** (-25.0 / 20.0)
    for i in range(n):
        a = 1.0 if i < n_on else a_off
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-35.0, sc_hp=0)
    b0_4k = n_on // 4096
    print(f"\n  --- dur_on={dur_on:.1f}s ({b0_4k} blk4k) -> -25 dB ---")
    for k4k in range(0, 40):
        b512 = (b0_4k + k4k) * 8
        if b512 >= len(La): break
        L_cur = La[b512]
        L_prv = La[b512 - 8] if b512 >= 8 else L_cur
        if k4k <= 2 or abs(L_cur - L_prv) > 0.005 or (12 <= k4k <= 32):
            print(f"    +{k4k:2d} blk4k ({k4k*4096/SR:5.2f}s): L={L_cur:10.5f}  dL={L_cur-L_prv:+9.5f}")

# 3. Branch 3 FALLING: 3s @ 0dB -> -10, -15, -20, -25, -30, -35 dB (exact plunge block!)
print("\n=== 3. BRANCH 3 PLUNGE BLOCK vs db_off (after 3s @ 0dB) ===")
for db_off in (-10.0, -15.0, -18.0, -20.0, -22.0, -25.0, -30.0, -35.0):
    n_on = 3 * SR
    n_off = 6 * SR
    n = n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_off = 10.0 ** (db_off / 20.0)
    for i in range(n):
        a = 1.0 if i < n_on else a_off
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-35.0, sc_hp=0)
    b0_4k = n_on // 4096
    # Find largest single-block drop (the plunge!) and print blocks around it
    drops = []
    for k4k in range(1, 68):
        b512 = (b0_4k + k4k) * 8
        if b512 < len(La):
            drops.append((k4k, La[b512] - La[b512 - 8], La[b512]))
    worst_k, worst_dL, worst_L = min(drops, key=lambda t: t[1])
    first_drop = next((k for k, d, L in drops if L < -0.98), -1)
    print(f"  off={db_off:5.1f} dB: first< -0.98 @+{first_drop:2d} | max_drop @+{worst_k:2d} (dL={worst_dL:+7.4f}, L={worst_L:8.4f}) | @+60:{La[(b0_4k+60)*8]:8.4f}")
