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
def get_L512(x, y, b):
    s0 = b * 512 + 256; s1 = (b + 1) * 512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
    if not gs: return None
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

def make_segs512(segs):
    tot = sum(n for n, _ in segs)
    N = tot * 512
    x = array.array("f", [0.0]*(2*N))
    pos = 0
    for nb, amp in segs:
        for i in range(pos, pos + nb*512):
            if amp > 0:
                v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
                x[2*i] = v; x[2*i+1] = v
        pos += nb*512
    return x

# Sec 1: Does det1_tau RESET on silence OR on a new attack peak?!
# Test A: 200 blks of -20 dB (tau adapts to 0.064s!) -> 10 blks of 0 dB -> 20 blks of -24 dB!
# Test B: 200 blks of -20 dB -> 100 blks of SILENCE -> 10 blks of 0 dB -> 20 blks of -24 dB!
# Test C: 10 blks of 0 dB -> 20 blks of -24 dB (t=0 baseline where tau starts at 64s!)
a0  = 1.0
a20 = 10.0**(-20.0/20.0)
a24 = 10.0**(-24.0/20.0)
print("=== Sec 1: Does det1_tau reset on attack or silence? (measure release from 0 dB -> -24 dB) ===")
for name, pre in [
    ("C: t=0 baseline (no pre)", []),
    ("A1: 50 blks -20 -> 0 -> -24", [(50, a20)]),
    ("A2: 200 blks -20 -> 0 -> -24", [(200, a20)]),
    ("A3: 500 blks -20 -> 0 -> -24", [(500, a20)]),
    ("B1: 200 -20 -> 50 sil -> 0 -> -24", [(200, a20), (50, 0.0)]),
    ("B2: 200 -20 -> 200 sil -> 0 -> -24", [(200, a20), (200, 0.0)]),
    ("D1: 200 -20 -> 30 blks 0 dB -> -24", [(200, a20), (20, a0)]),
]:
    segs = pre + [(10, a0), (20, a24)]
    x = make_segs512(segs)
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -24.0)])
    b0 = sum(n for n, _ in pre) + 10
    vals = [get_L512(x, y, b0 + db) for db in [0, 4, 6, 8, 10, 12, 16]]
    print(f"  {name:35s}: " + " ".join(f"{v:7.3f}" for v in vals))

# Sec 2: Inspect music_synth b=500..570 (why did b=550..559 have -0.166 dB error?!)
print("\n=== Sec 2: music_synth b=495..565 Oracle vs p170 (eb1=0 and eb1=1) ===")
import ctypes
SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
lib = ctypes.CDLL(f"{SCR}/p170_onset.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int
]
xm = array.array("f"); xm.frombytes((oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "00_in.f32").read_bytes())
rm = array.array("f"); rm.frombytes((oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "01_Norm.f32").read_bytes())
ym0 = array.array("f", [0.0]*len(xm))
ym1 = array.array("f", [0.0]*len(xm))
lib.run_sim(xm.buffer_info()[0], ym0.buffer_info()[0], len(xm)//2, 512,
            -18.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 1, 0, 0, 5)
lib.run_sim(xm.buffer_info()[0], ym1.buffer_info()[0], len(xm)//2, 512,
            -18.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 1, 60, 0, 0, 1, 0, 0, 5)
for b in range(500, 570, 4):
    Lo = get_L512(xm, rm, b); L0 = get_L512(xm, ym0, b); L1 = get_L512(xm, ym1, b)
    s0 = b*512; p512 = sum(xm[2*i]**2 + xm[2*i+1]**2 for i in range(s0, s0+512))/512.0
    print(f"  b={b:3d}: L_in={10*math.log10(max(p512,1e-18)):6.1f}  L_ora={Lo:8.4f}  exp={L0:8.4f}({L0-Lo:+.4f})  eul={L1:8.4f}({L1-Lo:+.4f})")
