import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def ulp(a, b): return abs(f2u(a) - f2u(b))

def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(x):
        if x <= T - (M + U): return M
        if x <= T: return (-M / (M + U)) * (x - T)
        return (-(abs(T) - D) / abs(T)) * (x - T)
    u = (L - T) / 5.5; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*(k+1)) + w3*pwl(T+5.5*(k+2))

def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(58):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

print("=== PART 1: EXACT B-SPLINE WITH DC_PROBE = 1/65536 ===")
DC = 1.0 / 65536.0
x_dc = array.array("f", [DC]*(2*512))
for L in [-30.0, -29.01, -29.001, -29.0, -28.999, -28.99, -28.5, -23.5, -18.0, -12.0, -6.5, 0.0]:
    y = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, L)])
    g144 = f32(y[2*144] / DC)
    g511 = f32(y[2*511] / DC)
    g_f = f32(10.0**(eval_d(L)/20.0))
    print(f"  L={L:8.3f}: g144=0x{f2u(g144):08x} g511=0x{f2u(g511):08x} pred=0x{f2u(g_f):08x}  ulp(511)={ulp(g511,g_f):2d}")

print("\n=== PART 2: EXACT ASYMPTOTIC tau_min (-24 for 6s -> 0 dBFS 0.1s -> -24 for 2s) ===")
a0 = 1.0
a24 = 10.0**(-24.0/20.0)
N = SR * 8
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    if SR*6 <= i < SR*6 + 4800:
        amp = a0
    else:
        amp = a24
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x[2*i] = v; x[2*i+1] = v
y = oracle.run_box("Norm", x, 2, block_size=64, overrides=[("Norm", 28, -28.0)])

# Exact 200 Hz smoother inversion at bs=64:
# For chunk c (samples c*64 .. c*64+63), constant u_c fed to y[i] = b0*u_c + z1; z1 = b0*u_c - a1*y[i]
# Wait: for i >= 144, g[i] = y[2*i] / x[2*(i-144)].
# From g[i] and g[i-1]: g[i] + a1*g[i-1] = b0*(u[i] + u[i-1])! Inside chunk c (i = c*64+1 .. c*64+63), u[i] == u[i-1] == u_c!
# So u_c = (g[i] + a1*g[i-1]) / (2*b0)!! Exact!
k200 = math.tan(math.pi * 200.0 / SR)
b0 = f32(k200 / (1.0 + k200))
a1 = f32((k200 - 1.0) / (1.0 + k200))

def get_u64(x, y, c):
    us = []
    for k in range(2, 64):
        i = c*64 + k
        x0 = x[2*(i-144)]; x1 = x[2*(i-1-144)]
        if i >= 145 and abs(x0) > 1e-4 and abs(x1) > 1e-4:
            g0 = y[2*i] / x0; g1 = y[2*(i-1)] / x1
            us.append((g0 + a1*g1) / (2.0*b0))
    us.sort()
    return us[len(us)//2]

L_f1 = -24.0 + 0.67770 - 1.0
c_drop = (SR*6 + 4800) // 64 # 4575
print(f"After 6s at -24, 0.1s at 0 dBFS -> -24 dBFS (c_drop={c_drop}):")
for c in range(c_drop + 120, c_drop + 320, 15):
    u1 = get_u64(x, y, c)
    u0 = get_u64(x, y, c - 1)
    L1 = inv_curve(20.0*math.log10(u1))
    L0 = inv_curve(20.0*math.log10(u0))
    if L0 > L1 + 1e-5 and L1 > L_f1 + 0.05:
        dt = 64.0 / SR
        c_rel = (L0 - L1) / (L0 - L_f1)
        tau = -dt / math.log(1.0 - c_rel)
        print(f"  c={c} (dt={(c-c_drop)*dt:.4f}s): L={L1:10.6f}  c_rel={c_rel:.8f}  tau={tau:.8f} s")

print("\n=== PART 3: EXACT PER-64-HOP tau1(c) ON 0 dBFS (0.1s) -> -24 dBFS AT bs=64 ===")
N2 = SR * 4
x2 = array.array("f", [0.0]*(2*N2))
for i in range(N2):
    amp = a0 if i < 4800 else a24
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x2[2*i] = v; x2[2*i+1] = v
y2 = oracle.run_box("Norm", x2, 2, block_size=64, overrides=[("Norm", 28, -28.0)])

pts = []
dt = 64.0 / SR
for c in range(400, 2600, 100):
    L0 = inv_curve(20.0*math.log10(get_u64(x2, y2, c-1)))
    L1 = inv_curve(20.0*math.log10(get_u64(x2, y2, c)))
    c_rel = (L0 - L1) / (L0 - L_f1)
    tau = -dt / math.log(1.0 - c_rel)
    pts.append((c, c*dt, c_rel, tau))
    print(f"  c={c:4d} (t={c*dt:7.5f}s): L={L1:10.6f}  c_rel={c_rel:.8f}  tau={tau:10.7f} s")

# Check consecutive ratios of (tau - tau_min) for tau_min candidates:
for tm in [0.064, 0.0641, 0.0642, 0.0645, 0.0648, 0.065, 1.0/15.625, 0.0635, 0.0625]:
    rats = []
    for k in range(2, len(pts)-1):
        r = (pts[k+1][3] - tm) / (pts[k][3] - tm)
        rats.append(r)
    spread = max(rats) - min(rats)
    mean_r = sum(rats)/len(rats)
    Tad = -(100*dt) / math.log(mean_r)
    # Extrapolate back to c=0
    t0s = [tm + (tau - tm) * math.exp(c*dt / Tad) for c, _, _, tau in pts[2:]]
    print(f"  tm={tm:.6f}: mean_r={mean_r:.7f} spread={spread:.7f}  T_ad={Tad:.7f} s  t0_mean={sum(t0s)/len(t0s):.6f} s (std={(max(t0s)-min(t0s)):.5f})")
