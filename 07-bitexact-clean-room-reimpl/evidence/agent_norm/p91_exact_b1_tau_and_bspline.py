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

print("=== PART 1: EXACT B-SPLINE AROUND -29.00 dB (using x_dc[0] == float32(1e-5)) ===")
x_dc = array.array("f", [1e-5]*(2*512))
x0 = x_dc[0]
for L in [-30.0, -29.01, -29.001, -29.0, -28.999, -28.99, -28.5, -23.5, -18.0, -12.0, -6.5, 0.0]:
    y = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, L)])
    g144 = f32(y[2*144] / x0)
    g511 = f32(y[2*511] / x0)
    g_d = 10.0**(eval_d(L)/20.0)
    g_f = f32(g_d)
    print(f"  L={L:8.3f}: g144=0x{f2u(g144):08x} g511=0x{f2u(g511):08x} pred=0x{f2u(g_f):08x}  ulp(511)={ulp(g511,g_f):2d}  dB_err={20*math.log10(g511/g_d):+.7f}")

print("\n=== PART 2: EXACT PER-HOP tau1(k) AT bs=64 ON const -24 dBFS (p28=-16, B2 frozen? Wait: let's probe b=0..500 at bs=512 & p28=-16!) ===")
# Wait: with p28=-16 and const -24 dBFS, B2 holds -16 until b=47 (95*512/2=47.5)!
# Better: use 1 kHz 0 dBFS for 100 ms (b=0..9) -> -24 dBFS! Then B1 attacks to -7.32 dBFS, while B2 only sees 10 blks of 0 dBFS (never exceeds -16) and B3 stays ~ -16!
# So B1 wins from t=0.10 s ALL THE WAY DOWN TO -16 dBFS (over 2+ seconds)!
N = SR * 4
a0 = 1.0
a24 = 10.0**(-24.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    amp = a0 if i < 512*10 else a24
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x[2*i] = v; x[2*i+1] = v
y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -28.0)])

# Invert exact 200 Hz smoother to get exact per-block u[b] and L[b]!
k200 = math.tan(math.pi * 200.0 / SR)
b0 = f32(k200 / (1.0 + k200))
a1 = f32((k200 - 1.0) / (1.0 + k200))

def get_L_end(b):
    s0 = b*512 + 384; s1 = (b+1)*512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

L_f1 = -24.0 + 0.67770 - 1.0
print(f"0 dBFS (10 blks = 0.1067 s) -> -24 dBFS (p28=-28), L_f1={L_f1:.5f}:")
Ls = {}
for b in range(10, 340):
    Ls[b] = get_L_end(b)
for b in [10, 12, 14, 15, 16, 17, 18, 20, 25, 30, 40, 50, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300]:
    if b > 15 and Ls[b-1] > Ls[b] + 1e-6 and Ls[b] > L_f1 + 0.05:
        dt = 512.0 / SR
        tau_1blk = -dt / math.log((Ls[b] - L_f1) / (Ls[b-1] - L_f1))
        t_mid = (b - 0.5) * 512.0 / SR
        print(f"  b={b:3d} (t={t_mid:6.4f}s): L={Ls[b]:10.6f}  tau_1blk={tau_1blk:10.6f} s")
    else:
        print(f"  b={b:3d} (t={(b-0.5)*512/SR:6.4f}s): L={Ls[b]:10.6f}")
