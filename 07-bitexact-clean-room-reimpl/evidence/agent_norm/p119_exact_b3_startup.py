import array, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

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
    if not gs: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

def make_segs(segs):
    tot = sum(n for n, _ in segs)
    N = tot * 4096
    x = array.array("f", [0.0]*(2*N))
    pos = 0
    for nb, amp in segs:
        for i in range(pos, pos + nb*4096):
            if amp > 0:
                v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
                x[2*i] = v; x[2*i+1] = v
        pos += nb*4096
    return x

a14 = 10.0**(-14.0/20.0)
a10 = 10.0**(-10.0/20.0)

print("=== 1. BLOCK-BY-BLOCK STARTUP X-RAY k=1..25 ON p28=-18 -> const -14 dBFS (Oracle vs Our C) ===")
for k in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 25, 30, 40]:
    x = make_segs([(k, a14), (1, a10)])
    yo = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -18.0)])
    ym = Stage01Norm(sample_rate=SR, exp_reset_lkfs=-18.0).process_interleaved(x, 2, 512)
    Lo = get_L4k(x, yo, k)
    Lm = get_L4k(x, ym, k)
    print(f"  k={k:2d} ({k*4096/SR:5.3f}s): ora={Lo:9.5f}  our={Lm:9.5f}  err={Lm-Lo:+.5f}")

print("\n=== 2. EXACT STARTUP ON speech (b=64..144) AND system_sounds (b=64..180) ===")
for name, b0, b1 in [("speech", 64, 144), ("system_sounds", 64, 176)]:
    cap_dir = oracle.CAPTURES_DIR / f"{name}_v100_Poff"
    x = oracle.read_f32(cap_dir / "00_in.f32")
    yo = oracle.read_f32(cap_dir / "01_Norm.f32")
    ym = Stage01Norm.from_introspect("Norm").process_interleaved(x, 2, 512)
    print(f"\n  [{name}] b={b0}..{b1}:")
    for b in range(b0, b1, 4):
        s0 = b*512+320; s1 = (b+1)*512
        go = [yo[2*i]/x[2*(i-144)] for i in range(s0, s1) if abs(x[2*(i-144)]) > 1e-5]
        gm = [ym[2*i]/x[2*(i-144)] for i in range(s0, s1) if abs(x[2*(i-144)]) > 1e-5]
        if len(go) < 4: continue
        go.sort(); gm.sort()
        Lo = inv_curve(20.0*math.log10(max(go[len(go)//2], 1e-12)))
        Lm = inv_curve(20.0*math.log10(max(gm[len(gm)//2], 1e-12)))
        p = sum(x[2*i]**2 + x[2*i+1]**2 for i in range(b*512, (b+1)*512)) / 512.0
        pin = 10.0*math.log10(max(p, 1e-18)) - 0.691
        print(f"    b={b:3d} (b%8={b%8}, k={b//8:2d}): in={pin:7.2f}  ora={Lo:8.4f}  our={Lm:8.4f}  err={Lm-Lo:+.4f}")
