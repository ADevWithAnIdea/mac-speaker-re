import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
def pwl_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    if L <= T: return -(M / (M + U)) * (L - T)
    return -((abs(T) - D) / abs(T)) * (L - T)
def bsp3_d(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return (t*t*t)/6.0
    return 0.0
def eval_d(L):
    h = 5.5; T = -12.0; k0 = int(math.floor((L - T) / h))
    return sum(pwl_d(T + k*h) * bsp3_d((L - (T + k*h)) / h) for k in range(k0 - 1, k0 + 3))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def get_L512(x, y, b):
    s0 = b * 512 + 384; s1 = (b + 1) * 512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    if len(gs) < 10: return None
    gs.sort()
    return inv_curve(20.0 * math.log10(max(gs[len(gs)//2], 1e-12)))

# === 1. TEST BRANCH 2 HYPOTHESIS: p_fast sampled every 512 -> 95-block median -> tau=2.3157s ===
print("=== 1. BRANCH 2 EXACT VERIFICATION ON const -24 dBFS (b=44..52 AND b=280..360) ===")
N = SR * 5
a24 = 10.0**(-24.0/20.0)
x = array.array("f", [0.0]*(2*N))
for i in range(N):
    v = math.sin(2.0*math.pi*1000.0*i/SR) * a24
    x[2*i] = v; x[2*i+1] = v
y_ref = oracle.run_box("Norm", x, 2, block_size=512)
# Also test a 0 dBFS step-up from L_init=-18 (to check exact attack median length & p_fast timing!)
N2 = SR * 2
x2 = array.array("f", [0.0]*(2*N2))
for i in range(N2):
    v = math.sin(2.0*math.pi*1000.0*i/SR) * 0.25 # -12 dBFS (so B1 = -19.3 < -18, B2 = -16.3 > -18!)
    x2[2*i] = v; x2[2*i+1] = v
y_ref2 = oracle.run_box("Norm", x2, 2, block_size=512)
print("  B2 attack on -12 dBFS from L_init=-18 (B1=-19.32 < -18, B2=-16.32 > -18!):")
for b in range(44, 62):
    Lv = get_L512(x2, y_ref2, b)
    print(f"    b={b:3d}: L={Lv:10.6f}")

# === 2. SWEEP param 45 (1, 2, 3, 5, 10) IN VAD=1 MODE ON -14 (10s) -> -18 (20s), p28=-25 ===
print("\n=== 2. SWEEP p45 = 1, 2, 3, 5, 10 (VAD=1) vs DEFAULT ON -14 (10s) -> -18 (16s), p28=-25 ===")
N3 = SR * 26
a14 = 10.0**(-14.0/20.0); a18 = 10.0**(-18.0/20.0)
x3 = array.array("f", [0.0]*(2*N3))
for i in range(N3):
    amp = a14 if i < SR*10 else a18
    v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
    x3[2*i] = v; x3[2*i+1] = v

for label, ov in [
    ("default (p35=0)", [("Norm", 28, -25.0)]),
    ("VAD=1 p45=1.0  ", [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 1.0)]),
    ("VAD=1 p45=2.0  ", [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 2.0)]),
    ("VAD=1 p45=2.5  ", [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 2.5)]),
    ("VAD=1 p45=3.0  ", [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 3.0)]),
    ("VAD=1 p45=5.0  ", [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 5.0)]),
    ("VAD=1 p45=10.0 ", [("Norm", 28, -25.0), ("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, 10.0)]),
]:
    y3 = oracle.run_box("Norm", x3, 2, block_size=512, overrides=ov)
    pts = [f"{get_L512(x3, y3, int((10+ds)*SR)//512):7.3f}" for ds in [0, 2, 4, 6, 8, 10, 12, 14]]
    print(f"  {label}: " + " ".join(pts))

# === 3. CHECK VAD=1 p45=2.0 ON music_synth AND system_sounds vs DEFAULT ===
print("\n=== 3. COMPARE ORACLE(default) vs ORACLE(VAD=1, p45=1..4) ON music_synth & system_sounds ===")
for clip in ["music_synth", "system_sounds", "speech"]:
    cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(cap_dir / "00_in.f32")
    y_def = oracle.read_f32(cap_dir / "01_Norm.f32")
    s = []
    for p45 in [1.0, 2.0, 3.0, 5.0, 10.0]:
        yv = oracle.run_box("Norm", xin, 2, block_size=512, overrides=[("Norm", 35, 1.0), ("Norm", 34, 1.0), ("Norm", 45, p45)])
        c = oracle.compare_f32(y_def, yv)
        s.append(f"p45={p45:4.1f}:{c['snr_db']:5.2f}dB")
    print(f"  {clip:15s}: " + " | ".join(s))
