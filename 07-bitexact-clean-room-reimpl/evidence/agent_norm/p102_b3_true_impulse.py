import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(z):
        if z <= T - (M + U): return M
        if z <= T: return (-M / (M + U)) * (z - T)
        return (-(abs(T) - D) / abs(T)) * (z - T)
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
def get_L4k(x, y, k):
    s1 = (k + 1) * 4096
    s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

a20 = 10.0**(-20.0/20.0)
a16 = 10.0**(-16.0/20.0)
a14 = 10.0**(-14.0/20.0)
a10 = 10.0**(-10.0/20.0)

def make_two_seg(n1, n2, amp1, amp2):
    N = (n1 + n2) * 4096
    x = array.array("f", [0.0]*(2*N))
    p = n1 * 4096
    for i in range(N):
        amp = amp1 if i < p else amp2
        v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
        x[2*i] = v; x[2*i+1] = v
    return x

def make_pulse(n1, np, n2, amp_bg, amp_p):
    N = (n1 + np + n2) * 4096
    x = array.array("f", [0.0]*(2*N))
    p0 = n1 * 4096; p1 = (n1 + np) * 4096
    for i in range(N):
        amp = amp_p if p0 <= i < p1 else amp_bg
        v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
        x[2*i] = v; x[2*i+1] = v
    return x

print("=== TEST 1: ZERO-TRANSIENT p28=-20.0, STEADY -20 -> 4-blk -14 PULSE -> -20 ===")
for T_pre in [20, 60, 120, 180, 240, 300, 360]:
    x = make_pulse(T_pre, 4, 150, a20, a14)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -20.0)])
    L0 = get_L4k(x, y, T_pre - 1)
    L4 = get_L4k(x, y, T_pre + 4)
    L8 = get_L4k(x, y, T_pre + 8)
    dk_brk = None
    for dk in range(9, 145):
        if get_L4k(x, y, T_pre + dk) < L8 - 1e-4:
            dk_brk = dk; break
    print(f"  T_pre={T_pre:3d} ({T_pre*4096/SR:5.2f}s): L_pre={L0:9.5f}  L4={L4:9.5f} (jump={L4-L0:+.5f})  dk_brk={str(dk_brk):>4s}")

print("\n=== TEST 2: PURE UNCLAMPED STEP-DOWN -14 (T_pre) -> -16 (p28=-18, B1 & B2 <= -18!) ===")
for T_pre in [40, 80, 120, 150, 180, 210, 240, 280, 340]:
    x = make_two_seg(T_pre, 160, a14, a16)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    L0 = get_L4k(x, y, T_pre - 1)
    vals = [get_L4k(x, y, T_pre + dk) for dk in [4, 10, 20, 40, 60, 80, 100, 140]]
    s = " ".join(f"{v:8.4f}" for v in vals)
    print(f"  T_pre={T_pre:3d} ({T_pre*4096/SR:5.2f}s) L0={L0:8.4f} | dk=[4,10,20,40,60,80,100,140]: {s}")

print("\n=== TEST 3: BLOCK-BY-BLOCK UNCLAMPED STEP-DOWN -14 -> -16 FOR T_pre=180 vs 300 (default vs VAD p45=5s) ===")
for T_pre in [180, 300]:
    x = make_two_seg(T_pre, 160, a14, a16)
    for label, ov in [("default", [("Norm", 28, -18.0)]),
                      ("VAD p45=5s", [("Norm", 28, -18.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)])]:
        y = oracle.run_box("Norm", x, 2, block_size=512, overrides=ov)
        print(f"\n  T_pre={T_pre} [{label}]:")
        prev = get_L4k(x, y, T_pre - 1)
        for dk in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 140]:
            L = get_L4k(x, y, T_pre + dk)
            L_prev = get_L4k(x, y, T_pre + dk - 1)
            print(f"    dk={dk:3d} ({dk*4096/SR:5.2f}s): L={L:9.5f}  dL/blk={L-L_prev:+.6f}")
