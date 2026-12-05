import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

def f2h(x):
    return hex(struct.unpack("<I", struct.pack("<f", x))[0])

# 1. Does first_chg depend on amplitude?
print("=== 1. first_chg vs amplitude (start=512, bs=64 and bs=512) ===")
for amp in [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]:
    n_frames = 16384
    x = array.array("f", [0.0]) * (2 * n_frames)
    for i in range(n_frames):
        x[2*i] = amp * math.sin(2.0 * math.pi * 1000.0 * i / SR) if i >= 512 else 0.0
        x[2*i+1] = dc
    res = []
    for bs in [64, 512]:
        y = oracle.run_box("Norm", x, block_size=bs)
        g = [y[2*i+1] / dc for i in range(n_frames)]
        fc = next((i for i in range(145, n_frames) if g[i] != g[144]), None)
        res.append(f"bs={bs}: fc={fc} (delta={fc-512 if fc else None}) dg0={g[fc]-g[fc-1] if fc else 0:+.3e}")
    print(f"  amp={amp:4.2f} ({20*math.log10(amp):+5.1f} dB): " + " | ".join(res))

# 2. Check exact g_init vs parameters (using short DC probe)
print("\n=== 2. g_init (n=144..511) vs parameters ===")
x_short = array.array("f", [0.0]) * (2 * 512)
for i in range(512):
    x_short[2*i] = dc
    x_short[2*i+1] = dc

def get_ginit(overrides=None, bs=512):
    y = oracle.run_box("Norm", x_short, block_size=bs, overrides=overrides)
    g144 = y[2*144] / dc
    g511 = y[2*511] / dc
    return g144, g511, 20*math.log10(g144) if g144 > 0 else -999.0

print("  default:", get_ginit())
for name, ov in [
    ("target=-12, exp=-12", [("Norm", 28, -12.0)]),
    ("target=-12, exp=-15", [("Norm", 28, -15.0)]),
    ("target=-12, exp=-18", [("Norm", 28, -18.0)]),
    ("target=-12, exp=-21", [("Norm", 28, -21.0)]),
    ("target=-12, exp=-24", [("Norm", 28, -24.0)]),
    ("target=-12, exp=-30", [("Norm", 28, -30.0)]),
    ("target=-12, exp=-40", [("Norm", 28, -40.0)]),
    ("target=-12, exp=-6",  [("Norm", 28, -6.0)]),
    ("target=-12, exp=-2",  [("Norm", 28, -2.0)]),
    ("target=-18, exp=-18", [("Norm", 2, -18.0), ("Norm", 28, -18.0)]),
    ("upRange=0",  [("Norm", 9, 0.0)]),
    ("upRange=6",  [("Norm", 9, 6.0)]),
    ("upRange=18", [("Norm", 9, 18.0)]),
    ("dnRange=0",  [("Norm", 5, 0.0)]),
    ("maxGain=4",  [("Norm", 4, 4.0)]),
    ("maxGain=20", [("Norm", 4, 20.0)]),
    ("enComp=0",   [("Norm", 31, 0.0)]),
    ("enAGC=1, enComp=0", [("Norm", 30, 1.0), ("Norm", 31, 0.0)]),
    ("enAGC=1, enComp=1", [("Norm", 30, 1.0), ("Norm", 31, 1.0)]),
    ("gainCurve=1", [("Norm", 32, 1.0)]),
    ("gainCurve=2", [("Norm", 32, 2.0)]),
    ("algo=1", [("Norm", 13, 1.0)]),
    ("algo=2", [("Norm", 13, 2.0)]),
    ("algo=4", [("Norm", 13, 4.0)]),
    ("renderQual=0", [("Norm", 3, 0.0)]),
    ("renderQual=1", [("Norm", 3, 1.0)]),
    ("renderQual=2", [("Norm", 3, 2.0)]),
    ("resetMode=0", [("Norm", 12, 0.0)]),
]:
    g144, g511, db = get_ginit(ov)
    print(f"  {name:24s}: g144={g144:.9f} ({db:+9.5f} dB) g511={g511:.9f}")

# 3. Check exact smoother filter transfer function from bs=512 block 4 (n=2048..2559)!
print("\n=== 3. Exact gain smoother analysis on bs=512 block 4 (n=2048..2559) ===")
x = array.array("f", [0.0]) * (2 * 4096)
for i in range(4096):
    x[2*i] = 0.5 * math.sin(2.0 * math.pi * 1000.0 * i / SR) if i >= 512 else 0.0
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512)
g = [y[2*i+1] / dc for i in range(4096)]
# If g[n] is output of 1st-order filter y[n] = b0*u[n] + b1*u[n-1] - a1*y[n-1] to a step u[n] = g_target for n>=2048:
# Then dg[n] = g[n] - g[n-1] satisfies dg[n] = (-a1) * dg[n-1] for n >= 2050!
ratios = []
for n in range(2050, 2100):
    r = (g[n] - g[n-1]) / (g[n-1] - g[n-2])
    ratios.append(r)
p_est = sum(ratios[:20]) / 20.0
print(f"  mean pole p = -a1 = {p_est:.10f} (min={min(ratios[:20]):.10f}, max={max(ratios[:20]):.10f})")
print(f"  dg[2049]/dg[2048] = {(g[2049]-g[2048])/(g[2048]-g[2047]):.10f} vs 1+p = {1+p_est:.10f}")
# Asymptote of block 4 (g[2559] should be very close since p^512 = 1.6e-6!)
print(f"  g[2555]={g[2555]:.9f}, g[2559]={g[2559]:.9f} (dB={20*math.log10(g[2559]):+.6f}), g[2560]={g[2560]:.9f}")
k_tan = (1.0 - p_est) / (1.0 + p_est)
fc_est = math.atan(k_tan) * SR / math.pi
tau_est = -1.0 / (SR * math.log(p_est))
print(f"  if bilinear 1st-order LPF: k={k_tan:.10f}, fc={fc_est:.6f} Hz")
print(f"  if exp(-1/(SR*tau)): tau={tau_est*1000:.6f} ms")
# Check in dB domain too! Is the smoother in LINEAR gain or dB gain?!
gdb = [20.0 * math.log10(v) if v > 0 else 0.0 for v in g]
ratios_db = [(gdb[n]-gdb[n-1])/(gdb[n-1]-gdb[n-2]) for n in range(2050, 2070)]
print(f"  dB-domain ratio: mean={sum(ratios_db)/len(ratios_db):.10f} (min={min(ratios_db):.10f}, max={max(ratios_db):.10f})")
print(f"  dB-domain dg[2049]/dg[2048] = {(gdb[2049]-gdb[2048])/(gdb[2048]-gdb[2047]):.10f}")
