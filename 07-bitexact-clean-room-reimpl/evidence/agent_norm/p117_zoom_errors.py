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

def get_L512(x, y, b):
    s0 = b*512 + 320; s1 = (b+1)*512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    if len(gs) < 4: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

def blk_rms_db(x, b):
    s0 = b*512; s1 = (b+1)*512
    p = sum(x[2*i]*x[2*i] + x[2*i+1]*x[2*i+1] for i in range(s0, s1)) / 512.0
    return 10.0*math.log10(max(p, 1e-18)) - 0.691

def zoom(name, ranges):
    cap_dir = oracle.CAPTURES_DIR / f"{name}_v100_Poff"
    x = oracle.read_f32(cap_dir / "00_in.f32")
    yo = oracle.read_f32(cap_dir / "01_Norm.f32")
    ym = Stage01Norm.from_introspect("Norm").process_interleaved(x, 2, 512)
    print(f"\n==================== {name} ====================")
    for r0, r1, step in ranges:
        print(f"--- b={r0}..{r1} ---")
        for b in range(r0, r1, step):
            lo = get_L512(x, yo, b)
            lm = get_L512(x, ym, b)
            pin = blk_rms_db(x, b)
            so = f"{lo:8.3f}" if lo is not None else "    None"
            sm = f"{lm:8.3f}" if lm is not None else "    None"
            se = f"{lm-lo:+7.3f}" if (lo is not None and lm is not None) else "    ---"
            print(f"  b={b:4d} (b%8={b%8}, t={b*512/SR:5.2f}s): in={pin:7.2f}  ora={so}  our={sm}  err={se}")

zoom("stepped_pink", [(88, 120, 2), (216, 250, 2), (792, 856, 4)])
zoom("system_sounds", [(150, 200, 2), (268, 304, 2)])
zoom("music_synth", [(216, 264, 4), (584, 640, 4)])
