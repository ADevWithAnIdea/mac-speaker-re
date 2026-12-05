import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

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
    for _ in range(55):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)
def get_L4096(x, y, k):
    b = k * 8
    s0 = b*512 + 384; s1 = (b+1)*512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    if len(gs) < 10: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

# Start at p28 = -10.0, play -14.0 dBFS for 25s (falls unclamped to -14.000!), then step to -16.0 dBFS (unclamped, > B2=-18.3!)
# Check BOTH default (p35=0) AND VAD=1, p45=5s!
for label, ov in [
    ("UNCLAMPED default (p35=0): -14 (25s) -> -16 (16s)", [("Norm", 28, -10.0)]),
    ("UNCLAMPED VAD=1 p45=5s:    -14 (25s) -> -16 (16s)", [("Norm", 28, -10.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)]),
    ("UNCLAMPED default (p35=0): -14 (15s) -> -16 (16s)", [("Norm", 28, -10.0)]),
]:
    T1 = 15 if "(15s)" in label else 25
    T2 = 16
    N = SR * (T1 + T2)
    a1 = 10.0**(-14.0/20.0); a2 = 10.0**(-16.0/20.0)
    x = array.array("f", [0.0]*(2*N))
    for i in range(N):
        amp = a1 if i < SR*T1 else a2
        v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=ov)
    k0 = (T1 * SR) // 4096
    print(f"\n=== {label} (k0={k0}, L[k0]={get_L4096(x,y,k0):.5f}) ===")
    # Print EVERY block for dk=0..20, then every 6 blocks for dk=24..160!
    prev = get_L4096(x, y, k0)
    for dk in list(range(0, 22)) + list(range(24, 156, 6)):
        Lv = get_L4096(x, y, k0 + dk)
        dL = Lv - prev
        step_k = 1 if dk <= 21 else (2 if dk == 24 else 6)
        print(f"  dk={dk:3d} ({dk*4096/SR:5.2f}s): L={Lv:9.5f}  dL/blk={dL/step_k:+.6f}")
        prev = Lv
