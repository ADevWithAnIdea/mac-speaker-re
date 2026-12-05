import array, json, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]

# 1. Print all Norm parameters from AID37_general.json
with open("/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json") as f:
    j = json.load(f)
for box in j["boxes"]:
    if box.get("name") == "Norm" or box.get("subtype") == "ldnm":
        print("=== ALL NORM PARAMETERS ===")
        params = box.get("parameters") or box.get("params") or []
        for p in params:
            print(f"  p{p.get('id',0):2d}: {str(p.get('name','')):48s} = {p.get('value')}  [{p.get('min')} .. {p.get('max')}]")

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
    # Measure at end of 4096-sample block k (sample (k+1)*4096 - 1)
    s1 = (k + 1) * 4096
    s0 = s1 - 128
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-5]
    gs.sort()
    return inv_curve(20.0*math.log10(max(gs[len(gs)//2], 1e-12)))

# 2. IMPULSE RESPONSE OF BRANCH 3!
# Steady -20 dBFS for T_pre (e.g., 10s vs 25s), then a 1-second (12 blocks of 4096) pulse at -14 dBFS, then -20 dBFS for 30s!
# Note: at -20 dBFS, B1 L_f1 = -20.32, B2 L_m5 = -24.32, L_m0 = -19.32 (wait: during -20 dBFS steady state, B2 sits at -19.32??
# Wait: B2 releases toward L_m0 = -19.32 ONLY if B2 started ABOVE -19.32! If p28 = -25, B2 stays at -24.32 during -20 dBFS,
# and during a 1.0s pulse at -14 dBFS (93 blocks of 512, MED_WIN_LEN=95 -> median NEVER switches if pulse < 47*512 = 0.50 s!!))
# GENIUS!! Make the pulse 4 blocks of 4096 = 16384 samples = 0.341 s (< 47*512 = 24064 samples -> B2 NEVER EVEN SEES IT!!)
# And B1 attacks to -14 + 0.678 - 8 = -21.322 < -20.013 -> B1 NEVER EVEN EXCEEDS B3!!
# So Branch 3 is 100.000% UNCONTAMINATED at EVERY SINGLE BLOCK!!
print("\n=== 2. PURE BRANCH 3 IMPULSE RESPONSE: -20 dBFS (T_pre) -> -14 dBFS (4 blks = 0.341s) -> -20 dBFS (30s) ===")
a20 = 10.0**(-20.0/20.0)
a14 = 10.0**(-14.0/20.0)
for T_pre_blks in [60, 180, 300]:  # 5.1s, 15.4s, 25.6s
    pulse_blks = 4
    post_blks = 360  # 30.7 s
    tot_blks = T_pre_blks + pulse_blks + post_blks
    N = tot_blks * 4096
    x = array.array("f", [0.0]*(2*N))
    p0 = T_pre_blks * 4096
    p1 = (T_pre_blks + pulse_blks) * 4096
    for i in range(N):
        amp = a14 if p0 <= i < p1 else a20
        v = math.sin(2.0*math.pi*1000.0*i/SR) * amp
        x[2*i] = v; x[2*i+1] = v
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -25.0)])
    L_base = get_L4k(x, y, T_pre_blks - 1)
    print(f"\n  T_pre={T_pre_blks} blks ({T_pre_blks*4096/SR:.2f}s), L_base={L_base:.5f}:")
    for dk in [0, 2, 4, 6, 8, 10, 12, 16, 20, 30, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 350]:
        k = T_pre_blks + dk
        L = get_L4k(x, y, k)
        dL = L - L_base
        print(f"    dk={dk:3d} ({dk*4096/SR:5.2f}s): L={L:9.5f}  dL={dL:+.5f}")
