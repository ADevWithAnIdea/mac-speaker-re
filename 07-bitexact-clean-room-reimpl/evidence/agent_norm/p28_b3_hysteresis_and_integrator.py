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

def run_L(x, bs=512, L_init=-18.0):
    ov = [("Norm", 6, 0.0), ("Norm", 10, 0.0), ("Norm", 28, L_init)]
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

# 1. Fine threshold sweep +0.5 .. +1.0 dB after 4s @ -14 dBFS
print("=== 1. FINE STEP THRESHOLD +0.5 .. +1.0 dB AFTER 4s @ -14 dBFS ===")
n1 = 48 * 4096
n2 = 24 * 4096
n = n1 + n2
for d_db in (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 1.00):
    x = array.array("f", [0.0] * (2 * n))
    a1 = 10.0 ** (-14.0 / 20.0)
    a2 = 10.0 ** ((-14.0 + d_db) / 20.0)
    for i in range(n):
        a = a1 if i < n1 else a2
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-18.0)
    vals = [f"+{k}:{La[(48+k)*8]:8.4f}" for k in (0, 1, 2, 3, 4, 8, 16)]
    print(f"  +{d_db:.2f} dB: " + " ".join(vals))

# 2. Check exact BS.1770 gated integrator (W=14 at L_init, 8-block momentary window, 10*log10(p)-0.691)
#    on step_transients (b = 0..250)!
print("\n=== 2. TEST BS.1770 GATED INTEGRATOR ON step_transients ===")
cap_dir = oracle.CAPTURES_DIR / "step_transients_v100_Poff"
xin = oracle.read_f32(cap_dir / "00_in.f32")
ref = oracle.read_f32(cap_dir / "01_Norm.f32")
nf = len(xin) // 2

# Filter xin through Stage 1 + 80 Hz HPF
b1_0, b1_1, b1_2 = 1.53512485958697, -2.69169618940638, 1.19839281085285
a1_1, a1_2 = -1.69065929318241, 0.73248077421585
k80 = math.tan(math.pi * 80.0 / SR)
nrm = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
b2_0, b2_1, b2_2 = nrm, -2.0*nrm, nrm
a2_1, a2_2 = 2.0*(k80*k80 - 1.0)*nrm, (1.0 - math.sqrt(2.0)*k80 + k80*k80)*nrm

z = [[0.0]*4, [0.0]*4]
p4k_list = []
acc = 0.0
for i in range(nf):
    if i == 512:
        z = [[0.0]*4, [0.0]*4]
    p = 0.0
    for ch in range(2):
        xi = xin[2*i + ch]
        t = b1_0*xi + z[ch][0]; z[ch][0] = b1_1*xi - a1_1*t + z[ch][1]; z[ch][1] = b1_2*xi - a1_2*t
        w = b2_0*t + z[ch][2]; z[ch][2] = b2_1*t - a2_1*w + z[ch][3]; z[ch][3] = b2_2*t - a2_2*w
        p += w * w
    acc += p
    if (i + 1) % 4096 == 0:
        p4k_list.append(acc / 4096.0)
        acc = 0.0

# Extract Oracle L at b = 200, 208, 216, 224, 232, 240, 248 (blk4k = 25, 26, 27, 28, 29, 30, 31)
ref_4k = {}
for k4k in range(24, 34):
    b = k4k * 8
    i0 = b * 512
    best_i, best_x = -1, 0.0
    for i in range(i0 + 256, i0 + 512):
        ax = abs(xin[2 * (i - 144)])
        if ax > best_x: best_x, best_i = ax, i
    ref_4k[k4k] = inv_curve(20.0 * math.log10(ref[2 * best_i] / xin[2 * (best_i - 144)]))

# Test exact BS.1770 running average with W_init = 12, 13, 14, 15, win_len = 4, 5, 8!
for win_len in (4, 5, 8):
    for W_init in (10, 12, 13, 14, 15):
        p_init = 10.0 ** ((-18.0 + 0.691) / 10.0)
        # Store (L_blk, p_blk) in list with initial W_init copies of (-18.0, p_init)
        bins = [(-18.0, p_init, float(W_init))]
        win = [0.0] * win_len
        L_out = {}
        for k4k, p4 in enumerate(p4k_list[:34]):
            win[k4k % win_len] = p4
            pm = sum(win) / win_len
            Lm = 10.0 * math.log10(max(pm, 1e-18)) - 0.691
            if Lm > -70.0:
                bins.append((Lm, pm, 1.0))
            # Ungated mean
            wt = sum(w for _, _, w in bins)
            pu = sum(p * w for _, p, w in bins) / wt
            Lu = 10.0 * math.log10(max(pu, 1e-18)) - 0.691
            # Relative gate (-10 dB vs -20 dB)
            wg = sum(w for L, _, w in bins if L >= Lu - 10.0)
            pg = sum(p * w for L, p, w in bins if L >= Lu - 10.0) / max(wg, 1e-12)
            Lg = 10.0 * math.log10(max(pg, 1e-18)) - 0.691
            L_out[k4k + 1] = Lg  # fires at k4k+1 (b % 8 == 0)!
        # Compare at k4k = 26, 27, 28, 29 (b = 208, 216, 224, 232)
        errs = [ref_4k[k] - L_out[k] for k in (26, 27, 28, 29)]
        max_e = max(abs(e) for e in errs)
        if max_e < 0.35:
            print(f"  win={win_len} W={W_init:2d} (rel=-10): max_e={max_e:.4f} | " + " ".join(f"k{k}:{ref_4k[k]:.3f}vs{L_out[k]:.3f}({ref_4k[k]-L_out[k]:+.3f})" for k in (26, 27, 28, 29)))
