import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    elif a < 2.0: t = 2.0 - a; return t*t*t / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_bspline_curve(L, h=5.5, T=-12.0, M=8.0, U=9.0, D=10.0):
    k0 = math.floor((L - T) / h)
    return sum(pwl_gain(T + k * h, T, M, U, D) * bspline3((L - (T + k * h)) / h) for k in range(k0 - 1, k0 + 3))

def inv_bspline(gdb):
    lo, hi = -60.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_bspline_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

# === 1. Detector 3 exact 4096-sample steps from t=0 to t=3.5s on -12 dBFS (where Det1 & Det2 stay below -18!) ===
# WAIT A SECOND! For amp=-12 dBFS (1 kHz L-only, L_steady = -16.35), Det1 = -22.35 < -18 and Det2 = -19.35 < -18!
# So amp=-12 dBFS ISOLATES DETECTOR 3 100% CLEANLY FROM t=0 TO t=4s!!
print("=== 1. PURE Detector 3 isolation! (1 kHz L-only, amp=-12 dBFS, L_inf=-16.35, bs=512) ===")
n_4s = 512 * 380
amp = 10.0 ** (-12.0 / 20.0)
x = array.array("f", [0.0]) * (2 * n_4s)
for i in range(n_4s):
    x[2*i] = amp * math.sin(2.0 * math.pi * 1000.0 * i / SR)
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512)
prev_L = -18.0
for b in range(380):
    g = y[2*(b*512 + 511) + 1] / dc
    L = inv_bspline(20.0 * math.log10(g))
    if abs(L - prev_L) > 1e-5:
        P = 10.0 ** (L / 10.0)
        print(f"  b={b:3d} (end={(b+1)*512:6d}, k4096={(b+1)/8:5.2f}, {(b+1)*512/SR*1000:7.1f}ms): L={L:+10.6f} dL={L-prev_L:+.6f} P={P:.8f}")
        prev_L = L

# Also do amp=-14 dBFS (L_inf=-18.35 -> BELOW -18!) and amp=-18 dBFS (L_inf=-22.35) to see Det3 going DOWN from -18!
print("\n=== 1b. PURE Detector 3 going DOWN from -18 (1 kHz L-only, amp=-18 dBFS, bs=512) ===")
amp18 = 10.0 ** (-18.0 / 20.0)
x18 = array.array("f", [0.0]) * (2 * n_4s)
for i in range(n_4s):
    x18[2*i] = amp18 * math.sin(2.0 * math.pi * 1000.0 * i / SR)
    x18[2*i+1] = dc
y18 = oracle.run_box("Norm", x18, block_size=512)
prev_L = -18.0
for b in range(380):
    g = y18[2*(b*512 + 511) + 1] / dc
    L = inv_bspline(20.0 * math.log10(g))
    if abs(L - prev_L) > 1e-4:
        print(f"  b={b:3d} (k4096={(b+1)/8:5.2f}, {(b+1)*512/SR*1000:7.1f}ms): L={L:+10.6f} dL={L-prev_L:+.6f}")
        prev_L = L

# === 2. Detector 3 memory length test: T_pre = 2, 4, 8, 16 s at 0 dBFS, then 4 s at -12 dBFS ===
print("\n=== 2. Detector 3 memory length: T_pre s @ 0 dBFS, then 4s @ -12 dBFS ===")
for t_pre in [2, 4, 8, 16]:
    nb_pre = int(t_pre * SR) // 512
    nb_post = 375 # 4.0 s
    n_tot = (nb_pre + nb_post) * 512
    x2 = array.array("f", [0.0]) * (2 * n_tot)
    for i in range(n_tot):
        a = 1.0 if i < nb_pre * 512 else amp
        x2[2*i] = a * math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x2[2*i+1] = dc
    y2 = oracle.run_box("Norm", x2, block_size=512)
    L0 = inv_bspline(20.0 * math.log10(y2[2*((nb_pre-1)*512+511)+1] / dc))
    L1 = inv_bspline(20.0 * math.log10(y2[2*((nb_pre+150)*512+511)+1] / dc))
    L2 = inv_bspline(20.0 * math.log10(y2[2*((nb_pre+nb_post-1)*512+511)+1] / dc))
    print(f"  T_pre={t_pre:2d}s: L_pre={L0:+8.4f} -> L@+1.6s={L1:+8.4f} -> L@+4.0s={L2:+8.4f} (dL_4s={L2-L0:+8.4f})")

# === 3. Detector 1 release scaling test: amp=1.0 vs amp=0.25 (12 kHz, 100 ms pulse, exp=-35) ===
print("\n=== 3. Detector 1 release scaling: amp=1.0 vs amp=0.25 (12 kHz, 100ms pulse, exp=-35, bs=512) ===")
n_3s = 512 * 280
for a_val in [1.0, 0.25]:
    x3 = array.array("f", [0.0]) * (2 * n_3s)
    for i in range(4800):
        x3[2*i] = a_val * math.sin(2.0 * math.pi * 12000.0 * i / SR)
    for i in range(n_3s):
        x3[2*i+1] = dc
    y3 = oracle.run_box("Norm", x3, block_size=512, overrides=[("Norm", 28, -35.0)])
    print(f"  amp={a_val}:")
    for b in [9, 15, 30, 50, 70, 90, 110, 130, 150, 170, 190, 210]:
        L = inv_bspline(20.0 * math.log10(y3[2*(b*512+511)+1] / dc))
        Lp = inv_bspline(20.0 * math.log10(y3[2*((b-1)*512+511)+1] / dc))
        print(f"    b={b:3d} ({(b+1)*512/SR*1000:6.1f}ms): L={L:+9.5f} dL/blk={L-Lp:+.6f}")
