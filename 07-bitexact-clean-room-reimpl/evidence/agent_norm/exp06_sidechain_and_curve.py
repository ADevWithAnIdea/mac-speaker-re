import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

# 1. Stereo channel summing in sidechain:
# Feed 1 kHz sine at amp=1.0 starting at n=0 for 4096 samples, bs=512, check g[511] (end of block 0) and g[4095]
print("=== 1. Stereo summing in sidechain (1 kHz sine, bs=512) ===")
n_frames = 4096
for label, fn in [
    ("L=1.0, R=0",         lambda i: (1.0 * math.sin(2*math.pi*1000*i/SR), dc)),
    ("L=0,   R=1.0",       lambda i: (dc, 1.0 * math.sin(2*math.pi*1000*i/SR))),
    ("L=1.0, R=1.0 (in)",  lambda i: (1.0 * math.sin(2*math.pi*1000*i/SR), 1.0 * math.sin(2*math.pi*1000*i/SR))),
    ("L=1.0, R=-1.0 (inv)",lambda i: (1.0 * math.sin(2*math.pi*1000*i/SR), -1.0 * math.sin(2*math.pi*1000*i/SR))),
    ("L=1/s2, R=1/s2",     lambda i: (math.sqrt(0.5)*math.sin(2*math.pi*1000*i/SR), math.sqrt(0.5)*math.sin(2*math.pi*1000*i/SR))),
    ("L=1/s2, R=-1/s2",    lambda i: (math.sqrt(0.5)*math.sin(2*math.pi*1000*i/SR), -math.sqrt(0.5)*math.sin(2*math.pi*1000*i/SR))),
    ("L=0.5, R=0.5",       lambda i: (0.5 * math.sin(2*math.pi*1000*i/SR), 0.5 * math.sin(2*math.pi*1000*i/SR))),
]:
    x = array.array("f", [0.0]) * (2 * n_frames)
    for i in range(n_frames):
        l, r = fn(i)
        x[2*i] = l
        x[2*i+1] = r
    y = oracle.run_box("Norm", x, block_size=512)
    # Extract gain at i = 511 and 4095 using whichever channel is bigger at i-144
    def get_g(idx):
        xl = x[2*(idx-144)]
        xr = x[2*(idx-144)+1]
        if abs(xl) >= abs(xr):
            return y[2*idx] / xl
        return y[2*idx+1] / xr
    g511 = get_g(511)
    g1023 = get_g(1023)
    g4095 = get_g(4095)
    print(f"  {label:22s}: g[511]={g511:.8f} ({20*math.log10(g511):+.5f} dB) | g[1023]={g1023:.8f} | g[4095]={g4095:.8f} ({20*math.log10(g4095):+.5f} dB)")

# 2. Frequency weighting filter measurement!
# Use a long enough sine (e.g., 4 seconds = 192000 samples? Wait, let's see how fast steady state is at -6 dBFS!)
# Actually even simpler: compare the gain after 0.5 s at different frequencies AND also match levels so g[1023] is identical!
# Using binary search on sine amplitude A(f) so that g[2047] equals g[2047] of 1 kHz at A=0.5!
# That gives the EXACT sidechain filter magnitude |H_sc(f)| to 0.0001 dB with ZERO dependence on the detector law!!
print("\n=== 2. Exact sidechain frequency response |H_sc(f)| (dB rel to 1 kHz) via nulling ===")
def measure_g_at_end(freq, amp, n_frames=4096, overrides=None):
    x = array.array("f", [0.0]) * (2 * n_frames)
    for i in range(n_frames):
        x[2*i] = amp * math.sin(2.0 * math.pi * freq * i / SR)
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512, overrides=overrides)
    return y[2*(n_frames-1)+1] / dc

def find_equiv_db(freq, g_ref, overrides=None):
    # Higher amp -> lower g (monotone decreasing around amp=1.0)
    lo, hi = -40.0, 40.0 # dB relative to amp=1.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        amp = 10.0 ** (mid / 20.0)
        g = measure_g_at_end(freq, amp, n_frames=4096, overrides=overrides)
        if g > g_ref:
            lo = mid
        else:
            hi = mid
    # |H(f)| / |H(1000)| = -mid dB (if we needed +X dB more input amp, filter has -X dB gain!)
    return -0.5 * (lo + hi)

freqs = [30, 50, 80, 100, 160, 250, 500, 1000, 2000, 4000, 6000, 8000, 12000, 16000, 20000]
configs = [
    ("stock (w=0, hp=1@80)", None),
    ("w=0, hp=0",            [("Norm", 10, 0.0)]),
    ("w=1, hp=0",            [("Norm", 36, 1.0), ("Norm", 10, 0.0)]),
]
results = {}
for cname, ov in configs:
    g_ref = measure_g_at_end(1000.0, 1.0, n_frames=4096, overrides=ov)
    print(f"\n  Config: {cname} (g_ref @ 1kHz, A=1.0 -> {g_ref:.8f}, {20*math.log10(g_ref):+.5f} dB)")
    vals = {}
    for f in freqs:
        db = find_equiv_db(f, g_ref, overrides=ov)
        vals[f] = db
    results[cname] = vals

print("\n  Freq(Hz) | stock(w=0,hp80) |   w=0, hp=0    |  diff(HPF80)   |   w=1, hp=0")
for f in freqs:
    s = results["stock (w=0, hp=1@80)"][f]
    w0 = results["w=0, hp=0"][f]
    w1 = results["w=1, hp=0"][f]
    print(f"  {f:7d}  | {s:+14.5f}  | {w0:+13.5f}  | {s-w0:+13.5f}  | {w1:+13.5f}")
