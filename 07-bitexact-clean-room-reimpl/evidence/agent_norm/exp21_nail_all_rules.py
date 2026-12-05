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

# === Q1a: Det1 release with duration=50, 100, 200, 400 ms at amp=1.0 (12 kHz, exp=-60) ===
print("=== Q1a: Det1 release vs pulse duration (amp=1.0, 12 kHz, exp=-60) ===")
n_3s = 512 * 260
for dur_ms in [50, 100, 200, 400]:
    dur_s = int(dur_ms * SR / 1000)
    x = array.array("f", [0.0]) * (2 * n_3s)
    for i in range(dur_s): x[2*i] = 1.0 * math.sin(2*math.pi*12000*i/SR)
    for i in range(n_3s): x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 28, -60.0)])
    b_end = dur_s // 512
    L_end = inv_bspline(20.0 * math.log10(y[2*(b_end*512+511)+1] / dc))
    b1 = b_end + 100; b2 = b_end + 180
    L1 = inv_bspline(20.0 * math.log10(y[2*(b1*512+511)+1] / dc))
    L1p = inv_bspline(20.0 * math.log10(y[2*((b1-1)*512+511)+1] / dc))
    L2 = inv_bspline(20.0 * math.log10(y[2*(b2*512+511)+1] / dc))
    L2p = inv_bspline(20.0 * math.log10(y[2*((b2-1)*512+511)+1] / dc))
    print(f"  dur={dur_ms:3d}ms: L_end={L_end:+8.4f} | +100b: L={L1:+8.4f} dL={L1-L1p:+.6f} | +180b: L={L2:+8.4f} dL={L2-L2p:+.6f}")

# === Q1b: Det1 release when followed by a quiet steady signal (-12, -24, -36, -60 dBFS) instead of silence! ===
print("\n=== Q1b: Det1 release after 100ms @ 0 dBFS into quiet steady X dBFS (12 kHz, exp=-60) ===")
for x_db in [-12, -24, -36, -60, -120]:
    a2 = 10.0 ** (x_db / 20.0) if x_db > -120 else 0.0
    x = array.array("f", [0.0]) * (2 * n_3s)
    for i in range(n_3s):
        a = 1.0 if i < 4800 else a2
        x[2*i] = a * math.sin(2*math.pi*12000*i/SR)
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 28, -60.0)])
    pts = [10, 30, 60, 110, 160, 220]
    res = []
    for b in pts:
        L = inv_bspline(20.0 * math.log10(y[2*(b*512+511)+1] / dc))
        Lp = inv_bspline(20.0 * math.log10(y[2*((b-1)*512+511)+1] / dc))
        res.append(f"b{b}:{L:+.2f}({L-Lp:+.4f})")
    print(f"  tail={x_db:+4d}dB: " + " ".join(res))

# === Q2: Detector 2 exact transition on 700 ms pulse (12 kHz, amp=0.5, exp=-60) ===
print("\n=== Q2: Detector 2 exact block-by-block onset (b=45..70) & release (b=110..170) on 700ms 12kHz pulse ===")
n_3s2 = 512 * 220
x = array.array("f", [0.0]) * (2 * n_3s2)
for i in range(65 * 512): # EXACTLY 65 blocks = 33280 samples = 693.33 ms!
    x[2*i] = 0.5 * math.sin(2*math.pi*12000*i/SR)
for i in range(n_3s2): x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 28, -60.0)])
Ls = [inv_bspline(20.0 * math.log10(y[2*(b*512+511)+1] / dc)) for b in range(220)]
print("  Onset b=46..66:")
for b in range(46, 66):
    print(f"    b={b:3d}: L={Ls[b]:+9.5f} dL={Ls[b]-Ls[b-1]:+.6f}")
print("  Release b=110..165:")
for b in range(110, 165):
    if abs(Ls[b] - Ls[b-1]) > 1e-4 or b in (110, 112, 113, 114, 115, 116, 160):
        print(f"    b={b:3d} (dt={b-65:2d} blks): L={Ls[b]:+9.5f} dL={Ls[b]-Ls[b-1]:+.6f}")

# === Q3: Why did amp=-18 update every 512 samples while amp=-36 switched to 4096 samples at b=208? ===
print("\n=== Q3: Update cadence (512 vs 4096) for amp=-18, -24, -30, -36 dBFS (1 kHz L-only, bs=512) ===")
n_4s = 512 * 380
for amp_db in [-18, -24, -30, -36]:
    a = 10.0 ** (amp_db / 20.0)
    x = array.array("f", [0.0]) * (2 * n_4s)
    for i in range(n_4s):
        x[2*i] = a * math.sin(2*math.pi*1000*i/SR)
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512)
    Ls = [inv_bspline(20.0 * math.log10(y[2*(b*512+511)+1] / dc)) for b in range(380)]
    # Find blocks where dL != 0
    chg_512 = [b for b in range(1, 380) if abs(Ls[b] - Ls[b-1]) > 1e-5 and (b % 8) != 0]
    chg_4096 = [b for b in range(1, 380) if abs(Ls[b] - Ls[b-1]) > 1e-5 and (b % 8) == 0]
    first_512 = chg_512[0] if chg_512 else None
    last_512 = chg_512[-1] if chg_512 else None
    print(f"  amp={amp_db:+3d}: non-mod8 changes={len(chg_512)} (first={first_512}, last={last_512}), mod8 changes={len(chg_4096)}")
    if last_512 and last_512 < 370:
        for b in range(max(1, last_512 - 5), min(380, last_512 + 12)):
            print(f"    b={b:3d} (m8={b%8}): L={Ls[b]:+9.5f} dL={Ls[b]-Ls[b-1]:+.6f}")
