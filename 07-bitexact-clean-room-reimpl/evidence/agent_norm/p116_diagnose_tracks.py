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
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-4]
    if len(gs) < 8: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

for name in ["system_sounds", "music_synth", "stepped_pink", "speech"]:
    cap_dir = oracle.CAPTURES_DIR / f"{name}_v100_Poff"
    x = oracle.read_f32(cap_dir / "00_in.f32")
    yo = oracle.read_f32(cap_dir / "01_Norm.f32")
    st = Stage01Norm.from_introspect("Norm")
    ym = st.process_interleaved(x, 2, 512)
    cmp = oracle.compare_f32(yo, ym)
    nb = (len(x) // 2) // 512
    print(f"\n=== {name} (SNR={cmp['snr_db']:.2f} dB, max_abs={cmp['max_abs']:.4e}, nb={nb}) ===")
    # Print every 32 blocks (0.34 s) and worst error blocks
    errs = []
    for b in range(nb):
        lo = get_L512(x, yo, b)
        lm = get_L512(x, ym, b)
        if lo is not None and lm is not None:
            errs.append((b, lo, lm, lm - lo))
    # Print top error windows & regular samples
    for b, lo, lm, e in errs[::24]:
        print(f"  b={b:4d} ({b*512/SR:5.2f}s): ora={lo:8.3f}  our={lm:8.3f}  err={e:+7.3f}")
    worst = sorted(errs, key=lambda t: abs(t[3]), reverse=True)[:5]
    print("  WORST 5:", "  ".join(f"b{b}(o={lo:.2f},m={lm:.2f},e={e:+.2f})" for b, lo, lm, e in worst))
