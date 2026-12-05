import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box = "ControlFreakHF"
x = array.array("f", [0.0] * (2 * 512))
x[2 * 100] = 1.0

# 1. Oracle flav=0 (linear!) impulse response of 2x OS!
ov0 = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 0), (box, 19, 0.0)]
yo0 = oracle.run_box(box, x, 2, block_size=512, overrides=ov0)
ym0 = Stage09ControlFreak.from_introspect(box, enable_limiter=0, enable_sat=1, os_mode=1, sat_flavor=0, deesser_strength=0.0).process_interleaved(x, 2, 512)

print("=== 2x OS flav=0 unit impulse y[100..148] (oracle vs current stage09_cfrk.c) ===")
max_err = 0.0
max_asym = 0.0
for m in range(49):
    vo = yo0[2*(100+m)]
    vm = ym0[2*(100+m)]
    vo_sym = yo0[2*(148-m)]
    err = vm - vo
    asym = vo - vo_sym
    if abs(err) > max_err: max_err = abs(err)
    if abs(asym) > max_asym: max_asym = abs(asym)
    if m <= 24:
        print(f"  m={m:2d} (n={100+m:3d}): or={vo:+.10f} ({f2u(vo):08x}) | sym_or={vo_sym:+.10f} ({f2u(vo_sym):08x}) asym={asym:+.2e} ({f2u(vo)-f2u(vo_sym):+d}u) | mod-or={err:+.2e}")
print(f"Max |mod - or| = {max_err:.3e} | Max |or[m] - or[48-m]| = {max_asym:.3e}")

# 2. Check flav=0 at bs=1 vs bs=512 AND scale invariance (A=0.5, 1.0, 2.0) AND odd vs even input index (n=100 vs n=101)!
yo0_bs1 = oracle.run_box(box, x, 2, block_size=1, overrides=ov0)
d_bs = sum(1 for i in range(len(x)) if f2u(yo0[i]) != f2u(yo0_bs1[i]))
print(f"bs=1 vs bs=512 diffs on flav=0: {d_bs}")

x101 = array.array("f", [0.0] * (2 * 512)); x101[2 * 101] = 1.0
yo0_101 = oracle.run_box(box, x101, 2, block_size=512, overrides=ov0)
d_shift = sum(1 for m in range(49) if f2u(yo0[2*(100+m)]) != f2u(yo0_101[2*(101+m)]))
print(f"Shift-invariance (imp@100 vs imp@101) diffs: {d_shift}")

# 3. Check 2x OS flav=1 on unit impulse (A = 1.0 and A = 4.5, max_sat=20 dB) vs current model!
for A in [1.0, 4.5]:
    xa = array.array("f", [0.0] * (2 * 512)); xa[2 * 100] = A
    ov1 = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 1), (box, 17, 20.0), (box, 19, 0.0)]
    yo1 = oracle.run_box(box, xa, 2, block_size=512, overrides=ov1)
    ym1 = Stage09ControlFreak.from_introspect(box, enable_limiter=0, enable_sat=1, os_mode=1, sat_flavor=1, max_sat_db=20.0, deesser_strength=0.0).process_interleaved(xa, 2, 512)
    errs = [ym1[2*(100+m)] - yo1[2*(100+m)] for m in range(49)]
    print(f"flav=1 A={A}: max|mod-or|={max(abs(e) for e in errs):.3e} | center[22..26]: {[f'{errs[k]:+.2e}' for k in range(22,27)]}")
