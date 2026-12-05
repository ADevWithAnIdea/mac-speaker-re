import array, math, random, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

p18_old = [-0.008985052, 0.016120173, -0.028804940, 0.051531751,
           -0.110726977, 1.052304268, 0.148649097, -0.064348511,
            0.035940055, -0.021273397, 0.011891911, 0.001849819]
p38_new = [-0.0204805918, 0.0358079597, -0.0630271882, 0.1099342480,
           -0.2168296576, 0.8440634012, 0.5034250617, -0.1802290976,
            0.0964567065, -0.0560242422, 0.0317117572, -0.0315798596]

box_lf = "ControlFreakLF"
T_eff = u2f(0x3f353bd4)

# Collect 60 vectors where ONLY p18 wins at n=205, and 60 vectors where ONLY p38 wins at n=205!
# Wait: we can pack ALL 60 trials into ONE SINGLE oracle call (1 trial per 512-sample block = 60 blocks = 0.05 seconds!!)
# GENIUS!! 1 single oracle call for 120 blocks instead of 120 separate oracle calls!!
def collect_batch(phase_idx, h_init, n_trials=120, seed=100):
    # phase_idx=3 -> p18 (m=5 is 1.0523), phase_idx=2 -> p38 (m=5 is 0.8441, m=6 is 0.5034)
    rng = random.Random(seed)
    phs = [list(reversed(p18_old)), list(reversed(p38_new)), p38_new, p18_old]
    vecs = []
    while len(vecs) < n_trials:
        # Generate 12-sample vector x[0..11] corresponding to m=0..11 (i.e. sample n-m = 205-m)
        if phase_idx == 3:
            # p18 dominant: x[5] = 1.0, x[6] = 0.25, others in [-0.45, +0.45]
            x = [f32(rng.uniform(-0.45, 0.45)) for _ in range(12)]
            x[5] = f32(rng.uniform(0.95, 1.4))
            x[6] = f32(rng.uniform(0.15, 0.45))
        else:
            # p38 dominant: x[5] = 1.0..1.4, x[6] = 0.7..1.0, others in [-0.45, +0.45]
            x = [f32(rng.uniform(-0.45, 0.45)) for _ in range(12)]
            x[5] = f32(rng.uniform(0.95, 1.4))
            x[6] = f32(rng.uniform(0.65, 1.05))
        # Check that ONLY phase_idx at n=205 wins by a margin >= 0.05 over ALL other n and phases!
        sig_loc = [0.0] * 40
        for m in range(12):
            sig_loc[20 - m] = x[m]  # n=20 corresponds to n=205
        target_val = abs(sum(phs[phase_idx][m] * sig_loc[20 - m] for m in range(12)))
        if target_val < 0.85: continue
        ok = True
        for n in range(6, 36):
            if abs(sig_loc[n]) > target_val - 0.05: ok = False; break
            for pi, ph in enumerate(phs):
                if n == 20 and pi == phase_idx: continue
                v = abs(sum(ph[m] * sig_loc[n - m] for m in range(12)))
                if v > target_val - 0.05: ok = False; break
            if not ok: break
        if ok:
            # Record sign of target sum
            sgn = 1.0 if sum(phs[phase_idx][m] * sig_loc[20 - m] for m in range(12)) > 0 else -1.0
            vecs.append((x, sgn))

    # Pack all n_trials into (n_trials + 2) blocks of 512!
    n_blk = n_trials + 2
    L = [0.0] * (n_blk * 512)
    for t, (x, sgn) in enumerate(vecs):
        b = t + 2
        for m in range(12):
            L[b * 512 + 205 - m] = x[m]
        for k in range(230, 250):
            L[b * 512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])

    # Invert each trial's exact target_out at b*512 + 256 using local 0-ULP TP=0!
    local_tp0 = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=0)
    # Also construct TP=0 batch to invert fast? No, just compute exact pk_est from out[2*(b*512+256)]!
    # Wait: at off=256 (which is 256%16==0!), what is sum(w_hs) in vDSP_conv? Let's check exact gain via local_tp0!
    outs = [out[2 * ((t + 2) * 512 + 256)] for t in range(n_trials)]
    pks = []
    # Quick Gauss-Jordan OLS on (X, y) where y = sgn * pk_est!
    for t in range(n_trials):
        g = outs[t] / 0.5
        pk = T_eff / g
        pks.append(pk * vecs[t][1])
    return vecs, outs, pks

def solve_ols(vecs, pks):
    # Solve (X^T X) h = X^T y in float64 via Gaussian elimination
    A = [[0.0]*12 for _ in range(12)]
    b = [0.0]*12
    for (x, _), y in zip(vecs, pks):
        for i in range(12):
            b[i] += x[i] * y
            for j in range(12):
                A[i][j] += x[i] * x[j]
    # Gaussian elimination with partial pivoting
    for i in range(12):
        piv = max(range(i, 12), key=lambda r: abs(A[r][i]))
        A[i], A[piv] = A[piv], A[i]
        b[i], b[piv] = b[piv], b[i]
        for r in range(i + 1, 12):
            f = A[r][i] / A[i][i]
            for c in range(i, 12): A[r][c] -= f * A[i][c]
            b[r] -= f * b[i]
    h = [0.0]*12
    for i in range(11, -1, -1):
        h[i] = (b[i] - sum(A[i][c] * h[c] for c in range(i + 1, 12))) / A[i][i]
    max_res = max(abs(sum(h[m]*x[m] for m in range(12)) - y) for (x, _), y in zip(vecs, pks))
    return h, max_res

print("Collecting 150 p18 vectors and 150 p38 vectors (2 oracle calls total!)...")
v18, o18, y18 = collect_batch(3, p18_old, n_trials=150, seed=101)
h18, r18 = solve_ols(v18, y18)
print(f"p18 OLS max residual = {r18:.3e}")
for m in range(12):
    print(f"  p18[{m:2d}]: ols={h18[m]:+.10f} ({hex(f2u(h18[m]))}) | old={p18_old[m]:+.10f} ({hex(f2u(p18_old[m]))}) | diff={h18[m]-p18_old[m]:+.3e}")

v38, o38, y38 = collect_batch(2, p38_new, n_trials=150, seed=202)
h38, r38 = solve_ols(v38, y38)
print(f"\np38 OLS max residual = {r38:.3e}")
for m in range(12):
    print(f"  p38[{m:2d}]: ols={h38[m]:+.10f} ({hex(f2u(h38[m]))}) | new={p38_new[m]:+.10f} ({hex(f2u(p38_new[m]))}) | diff={h38[m]-p38_new[m]:+.3e}")

print(f"\nSum(p18_ols) = {sum(h18):.10f}, Sum(p38_ols) = {sum(h38):.10f}")

# Save batch datasets to scratch so a tiny C coordinate-descent script can polish all 24 taps to 0/150 ULP!
out_dir = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk")
with open(out_dir / "tp_batch_p18.bin", "wb") as f:
    for (x, sgn), ov in zip(v18, o18):
        f.write(struct.pack("<12ff", *x, ov))
with open(out_dir / "tp_batch_p38.bin", "wb") as f:
    for (x, sgn), ov in zip(v38, o38):
        f.write(struct.pack("<12ff", *x, ov))
print("Saved tp_batch_p18.bin and tp_batch_p38.bin!")
