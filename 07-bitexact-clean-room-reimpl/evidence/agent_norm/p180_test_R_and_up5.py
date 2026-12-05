import array, ctypes, math, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
lib = ctypes.CDLL(f"{SCR}/p179_b3.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p
]

def snr_db(y, ref):
    num = den = 0.0
    for a, b in zip(y, ref):
        num += b * b; d = a - b; den += d * d
    return 10.0 * math.log10(num / max(den, 1e-30))

CLIPS = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {}
for c in CLIPS:
    x = array.array("f"); x.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "00_in.f32").read_bytes())
    r = array.array("f"); r.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "01_Norm.f32").read_bytes())
    data[c] = (x, r)

print("=== Sec 1: Test cdf_mode=1 (gated) vs cdf_mode=2 (gated + Lm>LI -> tau5) vs cdf_mode=3 (gated j<bI) ===")
for cm, cname in [(1, "gated"), (2, "g+up5"), (3, "g+lt ")]:
    for r0, r1 in [(1.30, 3.40), (1.20, 3.20), (1.00, 3.00), (0.80, 2.80), (0.50, 2.50)]:
        snrs = []
        for c in CLIPS:
            x, ref = data[c]
            y = array.array("f", [0.0]*len(x))
            lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                        -18.0, 26, 75, 4, 5, 11.72, r0, r1, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, cm, 0, 0, 5, 0)
            snrs.append(snr_db(y, ref))
        print(f"  {cname} R=[{r0:4.2f},{r1:4.2f}] | " + " ".join(f"{s:6.2f}" for s in snrs) + f" | mean={sum(snrs)/5:6.2f}")

# Sec 2: PROBE ORACLE DIRECTLY! Does tau stay 5.0 s or drop to 2.0 s when L_m > L_I while CDF(L_I) = 0.85?!
# Setup: -14 (120) -> -34 (100) [so CDF(L_I) = 0.85, tau = 2.0 s, L_I = -21.6 dB!] -> THEN step UP to -18 dB (20 blks)!
# Wait: -18 dB is ABOVE L_I (-21.6 dB), while CDF(L_I) is STILL 0.85 (since -34 is below L_I)!
# If tau ONLY depends on CDF(L_I), then during -18 dB, tau STAYS 2.0 s (fast rise)!
# If tau stays 5.0 s when L_m > L_I, then during -18 dB, tau JUMPS BACK to 5.0 s (slow rise)!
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
    s1 = (k + 1) * 4096; s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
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

a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0); a18 = 10.0**(-18.0/20.0); a16 = 10.0**(-16.0/20.0)
x_t = make_segs([(120, a14), (100, a34), (25, a18), (1, a16)])
yo = oracle.run_box("Norm", x_t, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
ys1 = array.array("f", [0.0]*len(x_t))
ys2 = array.array("f", [0.0]*len(x_t))
lib.run_sim(x_t.buffer_info()[0], ys1.buffer_info()[0], len(x_t)//2, 512,
            -14.0, 26, 75, 4, 5, 11.72, 1.20, 3.20, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 1, 0, 0, 5, 0)
lib.run_sim(x_t.buffer_info()[0], ys2.buffer_info()[0], len(x_t)//2, 512,
            -14.0, 26, 75, 4, 5, 11.72, 1.20, 3.20, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 2, 0, 0, 5, 0)
print("\n=== Sec 2: DIRECT ORACLE TEST: -14(120) -> -34(100) [CDF=0.85] -> -18(25) [Lm > LI!] ===")
for k in [219, 224, 228, 232, 236, 240, 244, 245]:
    Lo = get_L4k(x_t, yo, k); L1 = get_L4k(x_t, ys1, k); L2 = get_L4k(x_t, ys2, k)
    print(f"  k={k:3d}: L_ora={Lo:8.4f} | cm1(CDF only)={L1:8.4f}({L1-Lo:+.4f}) | cm2(up5)={L2:8.4f}({L2-Lo:+.4f})")
