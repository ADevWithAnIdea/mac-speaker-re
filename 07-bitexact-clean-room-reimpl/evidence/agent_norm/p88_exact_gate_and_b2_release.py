import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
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
    for _ in range(50):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)
def get_L512(x, y, b):
    s0 = b*512 + 256; s1 = (b+1)*512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    if len(gs) < 10: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

# 1. Exact gate cliff: L_on = -14 vs L_on = -22 (1s on / 3s off, T=24s)
print("=== 1. EXACT GATE CLIFF: L_on = -14 vs L_on = -22 (1s on / 3s off, T=24s) ===")
N = SR * 24
for L_on, offs in [(-14, [-40, -42, -43, -44, -45, -46, -48]), (-22, [-46, -48, -50, -52, -54, -56])]:
    a_on = 10.0**(L_on/20.0)
    print(f"  --- L_on = {L_on} dBFS ---")
    for L_off in offs:
        ao = 10.0**(L_off/20.0)
        x = array.array("f", [0.0]*(2*N))
        per = SR * 4
        for i in range(N):
            amp = a_on if (i % per) < SR else ao
            v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
            x[2*i] = v; x[2*i+1] = v
        y = oracle.run_box("Norm", x, 2, block_size=512)
        b_end = int(23.9 * SR) // 512
        Lv = get_L512(x, y, b_end)
        print(f"    L_off={L_off:4d} (rel={L_off-L_on:4d}): L_oracle={Lv:8.4f}" if Lv else f"    L_off={L_off}: None")

# 2. Verify Stage01Norm Branch 2 release on const -24 dBFS (5s)!
print("\n=== 2. VERIFY Stage01Norm BRANCH 2 RELEASE ON const -24 dBFS (5s) ===")
N2 = SR * 5
a24 = 10.0**(-24.0/20.0)
x2 = array.array("f", [0.0]*(2*N2))
for i in range(N2):
    v = math.sin(2.0*math.pi*1000.0*i/SR) * a24
    x2[2*i] = v; x2[2*i+1] = v
yr2 = oracle.run_box("Norm", x2, 2, block_size=512)
yp2 = Stage01Norm.from_introspect("Norm").process_interleaved(x2, 2, 512)
cmp2 = oracle.compare_f32(yr2, yp2)
print(f"  const -24 dBFS (5s, B1+B2 release): SNR={cmp2['snr_db']:.2f} dB, max_abs={cmp2['max_abs']:.3e}, max_ulp={cmp2['max_ulp']}")
for b in [46, 47, 48, 50, 100, 200, 290, 350, 440]:
    Lr = get_L512(x2, yr2, b); Lp = get_L512(x2, yp2, b)
    print(f"    b={b:3d}: ref={Lr:9.5f} prd={Lp:9.5f} err={Lr-Lp:+.6f} dB")
