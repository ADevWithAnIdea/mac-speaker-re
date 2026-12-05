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

# === 1. Exact check of Det1 attack on 12 kHz (amp=0.5, bs=64) against BS1770_s1 + Butter2(80) + 30ms 1-pole ===
b1_bs = [1.53512485958697, -2.69169618940638, 1.19839281085285]
a1_bs = [1.0, -1.69065929318241, 0.73248077421585]
k80 = math.tan(math.pi * 80.0 / SR)
n80 = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
b_hp80 = [n80, -2.0*n80, n80]
a_hp80 = [1.0, 2.0*(k80*k80 - 1.0)*n80, (1.0 - math.sqrt(2.0)*k80 + k80*k80)*n80]

def filter_biquad(x, b, a):
    y = [0.0] * len(x)
    z1 = z2 = 0.0
    b0, b1, b2 = b; _, a1, a2 = a
    for i, xi in enumerate(x):
        out = b0 * xi + z1
        z1 = b1 * xi - a1 * out + z2
        z2 = b2 * xi - a2 * out
        y[i] = out
    return y

print("=== 1. Det1 attack exact match (12 kHz, amp=0.5, bs=64) ===")
n_64 = 64 * 40
x = array.array("f", [0.0]) * (2 * n_64)
for i in range(n_64):
    x[2*i] = 0.5 * math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=64)
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = k200 / (1.0 + k200); a1_200 = (k200 - 1.0) / (1.0 + k200)
g_raw = [y[2*i+1] / dc for i in range(n_64)]

xL = [x[2*i] for i in range(n_64)]
wL = filter_biquad(filter_biquad(xL, b1_bs, a1_bs), b_hp80, a_hp80)
# Test 1-pole in power at 64-sample hop vs per-sample 1-pole!
alpha_64 = math.exp(-64.0 / (SR * 0.030))
alpha_1 = math.exp(-1.0 / (SR * 0.030))
p64 = 0.0
p1 = 0.0
# Compare L_ora vs 10*log10(p64) and 10*log10(p1)
for blk in range(4, 25):
    s0 = blk * 64
    e64 = sum(wL[i]*wL[i] for i in range(s0, s0 + 64)) / 64.0
    p64 = alpha_64 * p64 + (1.0 - alpha_64) * e64
    for i in range(s0, s0 + 64):
        p1 = alpha_1 * p1 + (1.0 - alpha_1) * (wL[i]*wL[i])
    n = blk * 64 + 50
    u = (g_raw[n] + a1_200 * g_raw[n-1]) / (2.0 * b0_200)
    L_ora = inv_bspline(20.0 * math.log10(u))
    if blk >= 8:
        L_p64 = 10.0 * math.log10(p64)
        L_p1 = 10.0 * math.log10(p1)
        print(f"  blk={blk:2d}: L_ora={L_ora:+9.5f} | L_p64={L_p64:+9.5f} (diff={L_ora-L_p64:+8.5f}) | L_p1={L_p1:+9.5f} (diff={L_ora-L_p1:+8.5f})")

# === 2. Check Det3 pure downward decay on amp=-36 dBFS (b=208..560, every 8 blocks) ===
print("\n=== 2. Pure Det3 downward decay (amp=-36 dBFS, b=208..560, bs=512) ===")
n_6s = 512 * 568
a36 = 10.0 ** (-36.0 / 20.0)
x36 = array.array("f", [0.0]) * (2 * n_6s)
for i in range(n_6s): x36[2*i] = a36 * math.sin(2*math.pi*1000*i/SR); x36[2*i+1] = dc
y36 = oracle.run_box("Norm", x36, block_size=512)
prev_L = None
for b in range(208, 568, 8):
    L = inv_bspline(20.0 * math.log10(y36[2*(b*512+511)+1] / dc))
    dL = (L - prev_L) if prev_L is not None else 0.0
    if b in (208, 216, 224, 232, 240, 280, 320, 360, 400, 440, 480, 520, 560):
        print(f"  b={b:3d} (k4096={b//8:2d}): L={L:+10.6f} dL={dL:+.6f}")
    prev_L = L

# === 3. Check b=44..60 for amp=-18, -24, -36 dBFS ===
print("\n=== 3. Downward onset at b=44..60 for amp=-18, -24, -36 dBFS ===")
n_1s = 512 * 70
for amp_db in [-18, -24, -36]:
    a = 10.0 ** (amp_db / 20.0)
    xq = array.array("f", [0.0]) * (2 * n_1s)
    for i in range(n_1s): xq[2*i] = a * math.sin(2*math.pi*1000*i/SR); xq[2*i+1] = dc
    yq = oracle.run_box("Norm", xq, block_size=512)
    print(f"  amp={amp_db}:")
    for b in range(45, 58):
        L = inv_bspline(20.0 * math.log10(yq[2*(b*512+511)+1] / dc))
        Lp = inv_bspline(20.0 * math.log10(yq[2*((b-1)*512+511)+1] / dc))
        print(f"    b={b:2d}: L={L:+10.6f} dL={L-Lp:+.6f}")

# === 4. Check Det3 with T_pre = 16s @ 0 dBFS -> 16s @ -12 dBFS (every 4096 samples) ===
print("\n=== 4. Det3 memory saturation: 16s @ 0 dBFS -> 10s @ -12 dBFS ===")
nb_pre = 1500 # 16.0 s
nb_post = 940 # 10.0 s
a12 = 10.0 ** (-12.0 / 20.0)
x_long = array.array("f", [0.0]) * (2 * (nb_pre + nb_post) * 512)
for i in range((nb_pre + nb_post) * 512):
    a = 1.0 if i < nb_pre * 512 else a12
    x_long[2*i] = a * math.sin(2*math.pi*1000*i/SR)
    x_long[2*i+1] = dc
y_long = oracle.run_box("Norm", x_long, block_size=512)
prev_L = inv_bspline(20.0 * math.log10(y_long[2*((nb_pre-1)*512+511)+1] / dc))
shown = 0
for b in range(nb_pre, nb_pre + nb_post):
    L = inv_bspline(20.0 * math.log10(y_long[2*(b*512+511)+1] / dc))
    if abs(L - prev_L) > 1e-5:
        if shown < 15 or shown % 10 == 0:
            print(f"  b={b:4d} (rel={b-nb_pre:3d}, dt={(b-nb_pre+1)*512/SR:5.2f}s): L={L:+9.5f} dL={L-prev_L:+.6f}")
        shown += 1
        prev_L = L
