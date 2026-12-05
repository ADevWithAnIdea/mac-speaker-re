import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

def f2h(x):
    return hex(struct.unpack("<I", struct.pack("<f", x))[0])

# === 1. Exact knee shape via 0.25 dB sweep around L=-12 and L=-29 ===
print("=== 1. Fine sweep around L=-12 (T=-12, M=8, U=9, D=10) ===")
x_short = array.array("f", [dc]) * (2 * 256)
s_left = -8.0 / 17.0
s_right = -2.0 / 12.0
ds = s_right - s_left # +0.303921568627451

Ls = [-12.0 + 0.5 * k for k in range(-14, 15)]
gdbs = []
for L in Ls:
    y = oracle.run_box("Norm", x_short, block_size=256, overrides=[("Norm", 28, L)])
    g = y[2*144] / dc
    gdbs.append(20.0 * math.log10(g))

print(f"ds = {ds:.10f}")
for i, (L, gdb) in enumerate(zip(Ls, gdbs)):
    x_rel = L - (-12.0)
    asym = s_left * x_rel if x_rel < 0 else s_right * x_rel
    diff = gdb - asym
    d2 = (gdbs[i+1] - 2*gdbs[i] + gdbs[i-1]) / (0.5**2) if 0 < i < len(Ls)-1 else 0.0
    w_est = d2 / ds
    print(f"  x={x_rel:+5.1f}: gdb={gdb:+11.7f} diff={diff:+10.7f} g''/ds={w_est:+.7f}")

# Check knee width dependence on parameters! Does knee width depend on U, M, D, or is it fixed?
print("\n=== 1b. Check knee at L=T=-12 when changing D and U ===")
for name, ov in [
    ("T=-12, M=8, U=9, D=10", [("Norm", 28, -12.0)]),
    ("T=-12, M=8, U=9, D=0",  [("Norm", 28, -12.0), ("Norm", 5, 0.0)]),
    ("T=-12, M=8, U=9, D=6",  [("Norm", 28, -12.0), ("Norm", 5, 6.0)]),
    ("T=-12, M=8, U=18, D=10",[("Norm", 28, -12.0), ("Norm", 9, 18.0)]),
    ("T=-12, M=16, U=9, D=10",[("Norm", 28, -12.0), ("Norm", 4, 16.0)]),
    ("T=-24, M=8, U=9, D=10", [("Norm", 2, -24.0), ("Norm", 28, -24.0)]),
]:
    y = oracle.run_box("Norm", x_short, block_size=256, overrides=ov)
    gdb = 20.0 * math.log10(y[2*144] / dc)
    # compute expected ds
    d_dict = {pid: val for _, pid, val in ov}
    T = d_dict.get(2, -12.0)
    M = d_dict.get(4, 8.0)
    U = d_dict.get(9, 9.0)
    D = d_dict.get(5, 10.0)
    sl = -M / (M + U)
    sr = -(abs(T) - D) / abs(T)
    ds_cur = sr - sl
    print(f"  {name:26s}: gdb(T)={gdb:+.7f}, ds={ds_cur:+.7f}, gdb/ds={gdb/ds_cur if abs(ds_cur)>1e-9 else 0:+.7f}")

# Check upper knee around L = T - (M + U) = -12 - 17 = -29!
print("\n=== 1c. Fine sweep around upper knee L = -29 (T - (M + U)) ===")
Ls2 = [-29.0 + 1.0 * k for k in range(-10, 11)]
gdbs2 = []
for L in Ls2:
    y = oracle.run_box("Norm", x_short, block_size=256, overrides=[("Norm", 28, L)])
    gdbs2.append(20.0 * math.log10(y[2*144] / dc))
ds2 = -8.0/17.0 - 0.0
for i, (L, gdb) in enumerate(zip(Ls2, gdbs2)):
    x_rel = L - (-29.0)
    asym = 8.0 if x_rel < 0 else 8.0 - (8.0/17.0) * x_rel
    diff = gdb - asym
    d2 = (gdbs2[i+1] - 2*gdbs2[i] + gdbs2[i-1]) if 0 < i < len(Ls2)-1 else 0.0
    print(f"  x={x_rel:+5.1f} (L={L:5.1f}): gdb={gdb:+11.7f} diff={diff:+10.7f} g''/ds2={d2/ds2:+.7f}")

# === 2. Test exact 200 Hz bilinear LPF on block 4 (n=2048..2559) of bs=512 ===
print("\n=== 2. Exact 200 Hz bilinear 1st-order LPF check ===")
x = array.array("f", [0.0]) * (2 * 4096)
for i in range(4096):
    x[2*i] = 0.5 * math.sin(2.0 * math.pi * 1000.0 * i / SR) if i >= 512 else 0.0
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512)
g = [y[2*i+1] / dc for i in range(4096)]

g0 = g[2047]
g1 = g[2559] # steady-state target of block 4!
# Wait: test standard 1st-order bilinear LPF at fc = 200.0 Hz:
# k = tan(pi * 200 / 48000)
# b0 = k / (1 + k), b1 = k / (1 + k), a1 = (k - 1) / (1 + k)
k = math.tan(math.pi * 200.0 / SR)
b0 = k / (1.0 + k)
b1 = b0
a1 = (k - 1.0) / (1.0 + k)
# Simulate in f64 DF1 / TDF2 starting from steady state g0
z1 = g0 * (1.0 - b0) # TDF-II steady state: out = b0*x + z1 => z1 = (1-b0)*g0
max_err = 0.0
for n in range(2048, 2560):
    out = b0 * g1 + z1
    z1 = b1 * g1 - a1 * out
    err = abs(out - g[n])
    if err > max_err:
        max_err = err
print(f"  200 Hz bilinear 1st-order LPF: b0={b0:.10f}, a1={a1:.10f}, max_abs_err={max_err:.3e}")
# Check first 8 samples of block 4
z1 = g0 * (1.0 - b0)
for n in range(2048, 2056):
    out = b0 * g1 + z1
    z1 = b1 * g1 - a1 * out
    print(f"    n={n}: oracle={g[n]:.9f} ({f2h(g[n])}) pred={out:.9f} ({f2h(out)}) diff={out-g[n]:+.3e}")
