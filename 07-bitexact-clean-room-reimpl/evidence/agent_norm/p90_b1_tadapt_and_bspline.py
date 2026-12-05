import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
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

def get_L512(x, y, b):
    s0 = b*512 + 384; s1 = (b+1)*512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

print("=== PART 1: EXACT B-SPLINE AROUND -29.00 dB ===")
x_dc = array.array("f", [1e-5]*(2*512))
for L in [-30.0, -29.01, -29.001, -29.0, -28.999, -28.99, -28.5, -23.5, -18.0, -12.0, -6.5, 0.0]:
    y = oracle.run_box("Norm", x_dc, 2, block_size=512, overrides=[("Norm", 28, L)])
    g144 = y[2*144] / 1e-5
    g511 = y[2*511] / 1e-5
    g_d = float(10.0**(eval_d(L)/20.0))
    g_f = struct.unpack("<f", struct.pack("<f", g_d))[0]
    print(f"  L={L:8.3f}: g144=0x{f2u(g144):08x} g511=0x{f2u(g511):08x} pred=0x{f2u(g_f):08x}  ulp(511)={ulp(g511,g_f):2d}  ulp(144)={ulp(g144,g_f):2d}  dB_err={20*math.log10(g511/g_d):+.7f}")

print("\n=== PART 2: EXACT tau1(t) AT -24, -30, -36 dBFS (LEVEL INDEPENDENCE?) ===")
N = SR * 4
for lvl in [-24.0, -30.0, -36.0]:
    a = 10.0**(lvl/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        v = math.sin(2.0*math.pi*1000.0*i/SR) * a
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -16.0)])
    L_f1 = lvl + 0.67770 - 1.0
    print(f"\n  lvl={lvl:.1f} dBFS (L_f1={L_f1:.5f}):")
    prev_L = get_L512(x, y, 20)
    prev_b = 20
    for b in [30, 40, 50, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260]:
        L = get_L512(x, y, b)
        dt = (b - prev_b) * 512.0 / SR
        if L > L_f1 + 0.01 and prev_L > L:
            tau_emp = -dt / math.log((L - L_f1) / (prev_L - L_f1))
            t_mid = 0.5 * (b + prev_b) * 512.0 / SR
            print(f"    b={b:3d} (t={t_mid:5.3f}s): L={L:9.5f}  tau_emp={tau_emp:9.5f} s")
        prev_L = L; prev_b = b
