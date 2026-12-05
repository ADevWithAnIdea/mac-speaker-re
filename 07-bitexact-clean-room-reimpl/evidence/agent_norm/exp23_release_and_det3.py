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

# === 1. Branch 3 PURE UNGATED decay: 16s @ 0 dBFS -> 10s @ -6 dBFS (never hits -10 LU gate!) ===
print("=== 1. Branch 3 PURE UNGATED decay: T_pre @ 0 dBFS -> 8s @ -6 dBFS (1 kHz L-only) ===")
a6 = 10.0 ** (-6.0 / 20.0)
for t_pre in [4, 8, 16, 30]:
    nb_pre = int(t_pre * SR) // 512
    nb_post = 750 # 8.0 s
    n_tot = (nb_pre + nb_post) * 512
    x = array.array("f", [0.0]) * (2 * n_tot)
    for i in range(n_tot):
        a = 1.0 if i < nb_pre * 512 else a6
        x[2*i] = a * math.sin(2*math.pi*1000*i/SR)
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512)
    L0 = inv_bspline(20.0 * math.log10(y[2*((nb_pre-1)*512+511)+1] / dc))
    # Find first change block and print several steps
    prev = L0
    chgs = []
    for b in range(nb_pre, nb_pre + nb_post):
        L = inv_bspline(20.0 * math.log10(y[2*(b*512+511)+1] / dc))
        if abs(L - prev) > 1e-5:
            chgs.append((b - nb_pre, L, L - prev))
            prev = L
    print(f"  T_pre={t_pre:2d}s: n_chgs={len(chgs)}, first={chgs[0] if chgs else None}")
    for rb, L, dL in chgs[:6] + chgs[-3:]:
        print(f"    rel_b={rb:3d} ({(rb+1)*512/SR:5.2f}s): L={L:+9.5f} dL={dL:+.6f}")

# === 2. Branch 3 PURE UPWARD from exp=-24 and exp=-30 (1 kHz L-only, amp=-12 dBFS, L_BS=-15.05) ===
print("\n=== 2. Branch 3 PURE UPWARD (amp=-12 dBFS, L_inf=-16.35) with exp=-18, -24, -30 ===")
a12 = 10.0 ** (-12.0 / 20.0)
n_5s = 512 * 480
x = array.array("f", [0.0]) * (2 * n_5s)
for i in range(n_5s): x[2*i] = a12 * math.sin(2*math.pi*1000*i/SR); x[2*i+1] = dc
for exp_v in [-18.0, -24.0, -30.0]:
    y = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 28, exp_v)])
    prev = exp_v
    chgs = []
    for b in range(480):
        L = inv_bspline(20.0 * math.log10(y[2*(b*512+511)+1] / dc))
        if abs(L - prev) > 1e-5:
            chgs.append((b, L, L - prev))
            prev = L
    print(f"  exp={exp_v:5.1f}: total chgs={len(chgs)}, first={chgs[0]}, last={chgs[-1]}")
    for b, L, dL in chgs[:8] + chgs[-4:]:
        print(f"    b={b:3d} (m8={b%8}, k4096={b/8:5.2f}): L={L:+9.5f} dL={dL:+.6f}")

# === 3. Branch 2 exact 2-level step (12 kHz, 1.0 -> 0.5 at b=150, exp=-60) ===
print("\n=== 3. Branch 2 2-level step: 1.0 (0..1.6s) -> 0.5 (1.6..4.0s) (12 kHz, exp=-60) ===")
n_4s = 512 * 380
x2 = array.array("f", [0.0]) * (2 * n_4s)
for i in range(n_4s):
    a = 1.0 if i < 150 * 512 else 0.5
    x2[2*i] = a * math.sin(2*math.pi*12000*i/SR)
    x2[2*i+1] = dc
y2 = oracle.run_box("Norm", x2, block_size=512, overrides=[("Norm", 28, -60.0)])
Ls = [inv_bspline(20.0 * math.log10(y2[2*(b*512+511)+1] / dc)) for b in range(380)]
for b in list(range(148, 160)) + list(range(195, 225)):
    print(f"  b={b:3d} (dt={b-150:+3d} blks): L={Ls[b]:+9.5f} dL={Ls[b]-Ls[b-1]:+.6f}")

# === 4. Branch 1 release law: 100ms @ 0 dBFS into -24 dB tail vs -120 dB (12 kHz, exp=-60) ===
print("\n=== 4. Branch 1 release fine trace (100ms @ 0 dBFS -> -24 dB tail, 12 kHz, exp=-60) ===")
n_3s = 512 * 240
a24 = 10.0 ** (-24.0 / 20.0)
x3 = array.array("f", [0.0]) * (2 * n_3s)
for i in range(n_3s):
    a = 1.0 if i < 4800 else a24
    x3[2*i] = a * math.sin(2*math.pi*12000*i/SR)
    x3[2*i+1] = dc
y3 = oracle.run_box("Norm", x3, block_size=512, overrides=[("Norm", 28, -60.0)])
Ls3 = [inv_bspline(20.0 * math.log10(y3[2*(b*512+511)+1] / dc)) for b in range(240)]
for b in range(10, 230, 10):
    dL = Ls3[b] - Ls3[b-1]
    dLp = Ls3[b-10] - Ls3[b-11] if b >= 20 else 0.0
    ratio = dL / dLp if abs(dLp) > 1e-6 else 0.0
    # Compute effective rate = dL / (Ls3[b] - (-31.033))
    rate = dL / (Ls3[b] - (-31.033))
    print(f"  b={b:3d} ({(b+1)*512/SR*1000:6.1f}ms): L={Ls3[b]:+9.5f} dL={dL:+.6f} rate={rate:+.7f} ratio10={ratio:.5f}")
