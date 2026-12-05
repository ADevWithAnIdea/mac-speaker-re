import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box_lf = "ControlFreakLF"
N = 4 * 512

# Local 0-ULP TP=0 inverter!
def invert_pk_f32(target_val, pk_est):
    # Our local Stage09ControlFreak(enable_sat=0, true_peak=0) is 0-ULP bit-exact!
    L0 = [0.0] * N
    for k in range(230, 250): L0[2*512 + k] = 0.5
    uc = f2u(pk_est)
    matches = []
    # Quick coarse check
    for du in range(-12, 13):
        L0[2*512 + 205] = u2f(uc + du)
        s0 = oracle.interleave([array.array("f", L0), array.array("f", L0)])
        o0 = Stage09ControlFreak.from_introspect(box_lf, enable_sat=0, true_peak=0).process_interleaved(s0, 2, 512)
        m0 = min(o0[2*(2*512 + o)] for o in range(254, 270))
        if m0 == target_val:
            matches.append(uc + du)
    return matches

def get_tp1_pk(wave_dict):
    L = [0.0] * N
    for idx, val in wave_dict.items():
        L[2*512 + idx] = val
    for k in range(230, 250):
        L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    target = min(out[2*(2*512 + o)] for o in range(254, 270))
    T_eff = u2f(0x3f353bd4)
    pk_est = T_eff / (target / 0.5)
    return invert_pk_f32(target, pk_est)

p18_k = [-0.008985052, 0.016120173, -0.028804940, 0.051531751,
         -0.110726977, 1.052304268, 0.148649097, -0.064348511,
          0.035940055, -0.021273397, 0.011891911, 0.001849819]
p38_k = [-0.020480744, 0.035808526, -0.063027567, 0.109933159,
         -0.216828023, 0.844061378, 0.503425050, -0.180230121,
          0.096458769, -0.056024095, 0.031711332, -0.031579370]
p58_k = list(reversed(p38_k))
p78_k = list(reversed(p18_k))

def extract_phase_taps(name, base_dict, n_peak, approx_h):
    print(f"\n--- {name} (n_peak={n_peak}) ---")
    base_ms = get_tp1_pk(base_dict)
    base_val = 0.5 * (u2f(base_ms[0]) + u2f(base_ms[-1]))
    print(f"  base={base_val:.10f} ({[hex(u) for u in base_ms]})")
    extr = []
    for m in range(12):
        idx = n_peak - m
        sgn = 1.0 if approx_h[m] >= 0 else -1.0
        delta = sgn * (0.25 if idx in base_dict else 0.75)
        wd = dict(base_dict)
        wd[idx] = wd.get(idx, 0.0) + delta
        ms = get_tp1_pk(wd)
        if not ms:
            print(f"  m={m:2d}: NO MATCH")
            extr.append(approx_h[m])
            continue
        v_mid = 0.5 * (u2f(ms[0]) + u2f(ms[-1]))
        h_est = (v_mid - base_val) / delta
        diff = h_est - approx_h[m]
        du = f2u(h_est) - f2u(approx_h[m]) if (h_est * approx_h[m] > 0) else 0
        print(f"  m={m:2d}: cur={approx_h[m]:+.10f} ({hex(f2u(approx_h[m]))}) | est={h_est:+.10f} ({hex(f2u(h_est))}) | diff={diff:+.3e} (du={du:+d})")
        extr.append(h_est)
    return extr

e18 = extract_phase_taps("p18", {200: 1.0, 199: 0.5}, 205, p18_k)
e78 = extract_phase_taps("p78", {200: 1.0, 201: 0.5}, 206, p78_k)
e38 = extract_phase_taps("p38", {200: 1.0, 199: 0.75}, 205, p38_k)
e58 = extract_phase_taps("p58", {200: 0.75, 199: 1.0}, 205, p58_k)

print("\n=== Check symmetry e78 vs rev(e18) and e58 vs rev(e38) ===")
for m in range(12):
    print(f"  m={m:2d}: |p18[m]-p78[11-m]|={abs(e18[m]-e78[11-m]):.3e}  |p38[m]-p58[11-m]|={abs(e38[m]-e58[11-m]):.3e}")
