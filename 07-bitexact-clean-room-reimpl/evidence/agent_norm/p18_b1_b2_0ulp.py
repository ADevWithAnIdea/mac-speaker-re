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

def run_L(x, bs=64, L_init=-35.0, sc_hp=0):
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

# 1. Exact sample-by-sample Branch 1 model (BOTH attack & release!) vs Oracle!
def sim_b1_exact(xL, bs, sc_hp=0, L_init=-35.0, tau_min=1/(2*math.pi*2.5), tau_init=1000/(2*math.pi*2.5), T_ad=1/(2*math.pi*0.25), c_mode="exp", update_tau_before=True, gate_on_f1=False, gate_thresh=-70.0):
    n = len(xL)
    b1_0, b1_1, b1_2 = 1.53512485958697, -2.69169618940638, 1.19839281085285
    a1_1, a1_2 = -1.69065929318241, 0.73248077421585
    if sc_hp:
        k = math.tan(math.pi * 80.0 / SR)
        nrm = 1.0 / (1.0 + math.sqrt(2.0)*k + k*k)
        b2_0, b2_1, b2_2 = nrm, -2.0*nrm, nrm
        a2_1, a2_2 = 2.0*(k*k - 1.0)*nrm, (1.0 - math.sqrt(2.0)*k + k*k)*nrm
    else:
        b2_0, b2_1, b2_2 = 1.0, -2.0, 1.0
        a2_1, a2_2 = -1.99004745483398, 0.99007225036621
    z1_1 = z1_2 = z2_1 = z2_2 = 0.0
    a_pf = math.exp(-1.0 / (SR * 0.030))
    dt = 64.0 / SR
    a_ad = math.exp(-dt / T_ad)
    pf = 0.0
    L_d1 = L_init
    tau = tau_init
    out = []
    for pos in range(0, n, bs):
        m = min(bs, n - pos)
        if pos == bs:
            z1_1 = z1_2 = z2_1 = z2_2 = 0.0
        for j in range(m):
            i = pos + j
            xi = xL[i]
            t = b1_0 * xi + z1_1
            z1_1 = b1_1 * xi - a1_1 * t + z1_2
            z1_2 = b1_2 * xi - a1_2 * t
            w = b2_0 * t + z2_1
            z2_1 = b2_1 * t - a2_1 * w + z2_2
            z2_2 = b2_2 * t - a2_2 * w
            pf = a_pf * pf + (1.0 - a_pf) * (w * w)
            if (i % 64) == 0:
                L_f1 = 10.0 * math.log10(max(pf, 1e-12)) - 1.0
                L_f8 = L_f1 - 7.0
                g_val = L_f1 if gate_on_f1 else L_f8
                if update_tau_before and g_val > gate_thresh:
                    tau = a_ad * tau + (1.0 - a_ad) * tau_min
                if L_f8 >= L_d1:
                    L_d1 = L_f8
                elif L_f1 < L_d1:
                    if c_mode == "exp":
                        c = 1.0 - math.exp(-dt / tau)
                    else:
                        c = dt / (tau + dt)
                    L_d1 = L_d1 + c * (L_f1 - L_d1)
                if (not update_tau_before) and g_val > gate_thresh:
                    tau = a_ad * tau + (1.0 - a_ad) * tau_min
        out.append(L_d1)
    return out

print("=== 1. EXACT SAMPLE-BY-SAMPLE BRANCH 1 ATTACK + RELEASE TEST (T_warm = 0, 2, 12 s) ===")
for T_warm in (0.0, 2.0, 12.0):
    n_w = int(round(T_warm * SR / 64)) * 64
    n_on = 9600
    n_off = 12800 # 200 blocks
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
    # Try exact tau_min=1/(2*pi*2.5) vs 0.06343, and tau_init=63.662 vs 60.0 vs 50.0, T_ad=0.63662 vs 0.64 vs 0.65!
    for label, tmin, tinit, tad, cm in [
        ("2.5/0.25/exp    ", 1/(2*math.pi*2.5), 1000/(2*math.pi*2.5), 1/(2*math.pi*0.25), "exp"),
        ("63.43ms/0.6366  ", 0.06343, 63.662, 1/(2*math.pi*0.25), "exp"),
        ("2.5/0.25/euler  ", 1/(2*math.pi*2.5), 1000/(2*math.pi*2.5), 1/(2*math.pi*0.25), "euler"),
    ]:
        Lm = sim_b1_exact(xL, 64, sc_hp=0, L_init=-35.0, tau_min=tmin, tau_init=tinit, T_ad=tad, c_mode=cm)
        errs = [(b - b0, La[b] - Lm[b]) for b in range(b0 + 35, b0 + 160) if La[b] > -22.0]
        max_e = max(abs(e[1]) for e in errs)
        e_atk = max(abs(La[b] - Lm[b]) for b in range(n_w // 64 + 1, b0))
        print(f"  Tw={T_warm:4.1f}s [{label}]: atk_max={e_atk:.5f} rel_max={max_e:.5f} | @40b:{errs[5][1]:+.5f} @60b:{errs[25][1]:+.5f} @100b:{errs[65][1]:+.5f} @140b:{errs[105][1]:+.5f}")

# 2. Check Branch 2 exact release block-by-block (b_end+48 .. b_end+75) & fit exact tau_b2!
print("\n=== 2. EXACT BRANCH 2 RELEASE BLOCK-BY-BLOCK & EXACT tau_b2 FIT ===")
n_on = 62 * 512
n_off = 2 * SR
n = n_on + n_off
x = array.array("f", [0.0] * (2 * n))
a_q = 10.0 ** (-40.0 / 20.0)
for i in range(n):
    a = 1.0 if i < n_on else a_q
    x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
La = run_L(x, bs=512, L_init=-35.0, sc_hp=0)
b_end = n_on // 512
# Simulate Branch 2 with N_med in (95, 96, 97, 98), tau_b2 in (1.5, 2.0, 2.5, 3.0)
# First print exact oracle L for b_end + 48..75!
for rel in range(48, 72):
    b = b_end + rel
    dL = La[b] - La[b - 1]
    print(f"  b_end+{rel:2d}: L={La[b]:10.6f}  dL/blk={dL:+9.6f}")

# 3. Check if Branch 1 tau_rel resets after 8s silence (reset timeout = 8s)!
print("\n=== 3. DOES tau_rel RESET AFTER 8s SILENCE (reset timeout = 8s)? ===")
# 5s @ -30dB (warms tau to 0.08s) -> T_sil silence -> 0.2s @ 0dB -> 0.2s silence
for T_sil in (1.0, 4.0, 7.5, 8.5, 10.0):
    n_w = 5 * SR
    n_s = int(round(T_sil * SR / 64)) * 64
    n_on = 9600
    n_off = 9600
    n = n_w + n_s + n_on + n_off
    x = array.array("f", [0.0] * (2 * n))
    a_w = 10.0 ** (-30.0 / 20.0)
    for i in range(n):
        if i < n_w: a = a_w
        elif i < n_w + n_s: a = 0.0
        elif i < n_w + n_s + n_on: a = 1.0
        else: a = 0.0
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=64, L_init=-35.0, sc_hp=0)
    b0 = (n_w + n_s + n_on) // 64
    print(f"  T_sil={T_sil:4.1f}s: L_before_burst={La[(n_w+n_s)//64 - 1]:8.4f} | L[b0]={La[b0]:8.4f} L[+60b]={La[b0+60]:8.4f} L[+100b]={La[b0+100]:8.4f}")
