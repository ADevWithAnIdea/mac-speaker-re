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
a14 = 10.0**(-14.0/20.0)
a10 = 10.0**(-10.0/20.0)

def make_pulse_sig(T_pre_blks, pulse_blks, post_blks, amp_bg, amp_p):
    tot = T_pre_blks + pulse_blks + post_blks
    N = tot * 4096
    x = array.array("f", [0.0]*(2*N))
    p0 = T_pre_blks * 4096
    p1 = (T_pre_blks + pulse_blks) * 4096
    for i in range(N):
        amp = amp_p if p0 <= i < p1 else amp_bg
        v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
        x[2*i] = v; x[2*i+1] = v
    return x

print("=== 1. EXACT BREAK BLOCK & DECAY FOR T_pre=300, pulse=-14 (4 blks): default vs VAD(p45=1,2,5,10) ===")
x300 = make_pulse_sig(300, 4, 220, a20, a14)
for name, ov in [
    ("default (p35=0)",          [("Norm", 28, -25.0)]),
    ("VAD=1, p45=1s",            [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 1.0)]),
    ("VAD=1, p45=2s",            [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 2.0)]),
    ("VAD=1, p45=5s",            [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)]),
    ("VAD=1, p45=10s",           [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 10.0)]),
    ("algo_ver=1",               [("Norm", 28, -25.0), ("Norm", 13, 1.0)]),
    ("algo_ver=2",               [("Norm", 28, -25.0), ("Norm", 13, 2.0)]),
    ("algo_ver=4",               [("Norm", 28, -25.0), ("Norm", 13, 4.0)]),
]:
    y = oracle.run_box("Norm", x300, 2, block_size=512, overrides=ov)
    L_pk = get_L4k(x300, y, 300 + 8)
    # Find first dk > 8 where L drops by > 1e-5 below L_pk
    dk_brk = None
    for dk in range(9, 215):
        if get_L4k(x300, y, 300 + dk) < L_pk - 1e-4:
            dk_brk = dk
            break
    L120 = get_L4k(x300, y, 300 + 120)
    L150 = get_L4k(x300, y, 300 + 150)
    L200 = get_L4k(x300, y, 300 + 200)
    print(f"  {name:18s}: L_pk={L_pk:9.5f}  dk_brk={str(dk_brk):>4s} ({(dk_brk*4096/SR if dk_brk else 0):5.2f}s)  L120={L120:9.5f} L150={L150:9.5f} L200={L200:9.5f}")

# Print exact block-by-block around dk_brk for default:
y_def = oracle.run_box("Norm", x300, 2, block_size=512, overrides=[("Norm", 28, -25.0)])
print("\n  Block-by-block around dk_brk (default, T_pre=300):")
for dk in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 110, 112, 114, 115, 116, 117, 118, 119, 120, 121, 122, 125, 130, 140]:
    print(f"    dk={dk:3d} ({dk*4096/SR:6.3f}s): L={get_L4k(x300, y_def, 300+dk):10.6f}")

print("\n=== 2. SWEEP T_pre WITH -10 dBFS PULSE (4 blks) ON -20 dBFS BG (p28=-25) ===")
for T_pre in [20, 40, 60, 90, 120, 150, 180, 210, 240, 270, 300, 360]:
    xp = make_pulse_sig(T_pre, 4, 200, a20, a10)
    yp = oracle.run_box("Norm", xp, 2, block_size=512, overrides=[("Norm", 28, -25.0)])
    L0 = get_L4k(xp, yp, T_pre + 0)
    Lpk = get_L4k(xp, yp, T_pre + 8)
    dk_brk = None
    for dk in range(9, 195):
        if get_L4k(xp, yp, T_pre + dk) < Lpk - 2e-4:
            dk_brk = dk
            break
    Lend = get_L4k(xp, yp, T_pre + 190)
    print(f"  T_pre={T_pre:3d} ({T_pre*4096/SR:5.2f}s): L_dk0={L0:9.5f}  L_pk={Lpk:9.5f} (jump={Lpk-L0:+.5f})  dk_brk={str(dk_brk):>4s} ({(dk_brk*4096/SR if dk_brk else 0):5.2f}s)  L190={Lend:9.5f}")
