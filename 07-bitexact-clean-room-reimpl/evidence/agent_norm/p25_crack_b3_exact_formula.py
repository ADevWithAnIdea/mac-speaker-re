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

# 1. Exact Branch 3 momentary window length!
# Feed 2s of -20 dB (so L_det3 = -20.97, Branch 1/2 are low), then a SINGLE 4096-sample pulse of 0 dBFS, then -20 dB!
# Watch how many 4096-sample blocks L_det3 keeps rising after the single pulse!
print("=== 1. BRANCH 3 MOMENTARY WINDOW LENGTH (2s @ -20dB -> 1 blk4k @ 0dB -> 2s @ -20dB) ===")
n_pre = 24 * 4096
n_pls = 1 * 4096
n_post = 24 * 4096
n = n_pre + n_pls + n_post
x = array.array("f", [0.0] * (2 * n))
a_lo = 10.0 ** (-20.0 / 20.0)
for i in range(n):
    a = 1.0 if (n_pre <= i < n_pre + n_pls) else a_lo
    x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
La = run_L(x, bs=512, L_init=-21.0)
for k4k in range(22, 42):
    b512 = k4k * 8
    dL = La[b512] - La[b512 - 8]
    print(f"  blk4k={k4k:2d} (rel={k4k-24:+2d}): L={La[b512]:10.5f}  dL={dL:+9.5f}")

# 2. Exact Branch 3 rising curve WITHOUT Branch 1/2 masking!
# Set param 44 = -3.0? Even better: start at L_init = -18.0 and feed a -12 dBFS 12 kHz tone!
# At -12 dBFS 12 kHz: Branch 1 = -18.97 (< -18!), Branch 2 = -15.97 (at blk512=49), Branch 3 target = -12.97!
# Wait: even cleaner: feed -10 dBFS with L_init = -15.0:
#   Branch 1 = -16.97 (NEVER > -15!), Branch 2 = -13.97, Branch 3 target = -10.97!
# Even cleaner: feed -14 dBFS with L_init = -18.0 -> Branch 1 = -20.97, Branch 2 = -17.97 (just touches!), Branch 3 target = -14.97!
print("\n=== 2. CLEAN BRANCH 3 RISING FROM -18.0 TO -14.97 (-14 dBFS 12 kHz, Branch 1/2 COMPLETELY BELOW!) ===")
n = 60 * 4096
x = array.array("f", [0.0] * (2 * n))
amp = 10.0 ** (-14.0 / 20.0)
for i in range(n):
    x[2 * i] = amp * math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
La = run_L(x, bs=512, L_init=-18.0)
L_ss = -14.96921
for k4k in range(0, 35):
    b512 = k4k * 8
    L = La[b512]
    dL = L - La[b512 - 8] if k4k > 0 else 0.0
    p_rat = 10.0 ** ((L - L_ss) / 10.0)
    print(f"  blk4k={k4k:2d}: L={L:10.6f}  dL={dL:+9.6f}  p/p_ss={p_rat:.6f}")

# 3. Check silence-to-quiet -1.5 dB catch-up exact trigger!
# Play 2.0s of -10 dBFS (so L_det3 = -10.97), then T_sil of silence (5, 10, 15, 20, 25, 30, 40 blks of 512),
# then 0.5s of -28 dBFS! Check EXACTLY which T_sil triggers the -1.5 dB drop AND on which block after silence it fires!
print("\n=== 3. EXACT SILENCE-TO-QUIET -1.5 dB CATCH-UP TRIGGER ===")
for n_sil_512 in (5, 10, 15, 20, 22, 24, 25, 26, 28, 30, 40):
    n_on = 200 * 512   # ~2.13s @ -10 dB
    n_sil = n_sil_512 * 512
    n_q = 40 * 512     # ~0.43s @ -28 dB
    n = n_on + n_sil + n_q
    x = array.array("f", [0.0] * (2 * n))
    a1 = 10.0 ** (-10.0 / 20.0)
    a2 = 10.0 ** (-28.0 / 20.0)
    for i in range(n):
        if i < n_on: a = a1
        elif i < n_on + n_sil: a = 0.0
        else: a = a2
        x[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        x[2 * i + 1] = DC_PROBE
    La = run_L(x, bs=512, L_init=-15.0)
    b_res = (n_on + n_sil) // 512
    L_pre = La[b_res - 1]
    # Find first drop > 0.5 dB after b_res
    trig = next(((b - b_res, La[b] - L_pre) for b in range(b_res, b_res + 35) if La[b] < L_pre - 0.5), None)
    print(f"  n_sil={n_sil_512:2d} blks ({n_sil_512*512/SR*1000:5.1f}ms): L_pre={L_pre:8.4f}  trig={trig}")

# 4. Also check speech blks 390..430 input RMS to see how long speech was silent before b=423!
print("\n=== 4. SPEECH blks 395..430 INPUT LEVELS ===")
cap_dir = oracle.CAPTURES_DIR / "speech_v100_Poff"
xin = oracle.read_f32(cap_dir / "00_in.f32")
for b in range(395, 430):
    i0 = b * 512
    rms = math.sqrt(sum(xin[2*i]**2 + xin[2*i+1]**2 for i in range(i0, i0+512)) / 512.0)
    print(f"  speech b={b:3d}: in_rms={20*math.log10(max(rms,1e-9)):6.1f} dB")
