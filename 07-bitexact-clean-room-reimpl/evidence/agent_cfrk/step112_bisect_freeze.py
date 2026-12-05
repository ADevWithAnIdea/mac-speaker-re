import array, math, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

box = "ControlFreakLF"
# Print param IDs from introspect
info = oracle.load_introspect("AID37_general")
box_info = next(b for b in info["boxes"] if b["name"] == box)
thresh_id = None
for p in box_info["params"]:
    if p["name"] == "Threshold":
        thresh_id = p["id"]
print(f"Threshold param id = {thresh_id}")
T_eff = 0.9999976754188538 * (10.0 ** (-3.0 / 20.0))

def test_case(tp, blk2_sig, end_off=505, thresh_db=-3.0, blk3_amp=0.1):
    N = 8 * 512
    L = [0.1] * N
    R = [0.1] * N
    start = 2 * 512 + end_off - len(blk2_sig)
    for k, v in enumerate(blk2_sig):
        L[start + k] = v; R[start + k] = v
    for b in (3, 4, 5, 6):
        for i in range(b * 512, (b + 1) * 512):
            L[i] = blk3_amp; R[i] = blk3_amp
    for i in range(6 * 512 + 400, 6 * 512 + 420):
        L[i] = 0.95; R[i] = 0.95

    sig = oracle.interleave([array.array("f", L), array.array("f", R)])
    ov = [(box, 16, 0), (box, 6, tp)]
    if thresh_db != -3.0:
        ov.append((box, thresh_id, thresh_db))
    out = oracle.run_box(box, sig, 2, block_size=512, overrides=ov)
    def mg(blk, o0, o1):
        m = 10.0
        for off in range(o0, o1):
            f = blk * 512 + off
            g = out[2 * f] / L[f - 24]
            if g < m: m = g
        return m
    g2_min = mg(2, 400, 512)
    g2_last = out[2 * (2*512 + 511)] / L[2*512 + 511 - 24]
    g3_min = mg(3, 0, 100)
    g6_min = mg(6, 0, 100)
    frozen = (g3_min > 0.99999 and g6_min < 0.9999)
    return frozen, g2_min, g2_last, g3_min, g6_min

print("=== 1. Sweep end_off for fixed TP=1 a=0.450 ===")
for eo in [450, 470, 485, 490, 495, 498, 500, 502, 504, 505, 507, 510]:
    fr, g2m, g2l, g3m, g6m = test_case(1, [-0.45, 0.45, 0.45, -0.45], end_off=eo)
    print(f"  end_off={eo:3d}: g2_min={g2m:.6f} g2_last={g2l:.6f} g3_min={g3m:.6f} g6_min={g6m:.6f}  {'FROZEN!' if fr else 'drained'}")

print("\n=== 2. Binary search `a` for TP=1 at end_off=505, 500, 495, 480 ===")
for eo in [505, 500, 495, 480]:
    lo, hi = 0.40, 0.55
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        fr, g2m, g2l, g3m, g6m = test_case(1, [-mid, mid, mid, -mid], end_off=eo)
        if fr:
            lo = mid
        else:
            hi = mid
    fr_lo, g2m_lo, g2l_lo, _, g6_lo = test_case(1, [-lo, lo, lo, -lo], end_off=eo)
    fr_hi, g2m_hi, g2l_hi, g3_hi, _ = test_case(1, [-hi, hi, hi, -hi], end_off=eo)
    print(f"  end_off={eo:3d}:")
    print(f"    FROZEN  a={lo:.8f}: g2_min={g2m_lo:.8f} g2_last={g2l_lo:.8f} g6_min={g6_lo:.8f}")
    print(f"    DRAINED a={hi:.8f}: g2_min={g2m_hi:.8f} g2_last={g2l_hi:.8f} g3_min={g3_hi:.8f}")

print("\n=== 3. Check Threshold dependence (-6 dB, -3 dB, 0 dB) at end_off=505 ===")
for tdb in [-6.0, -3.0, 0.0]:
    sc = 10.0 ** (tdb / 20.0)
    lo, hi = 0.55 * sc, 0.85 * sc
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        fr, _, _, _, _ = test_case(1, [-mid, mid, mid, -mid], end_off=505, thresh_db=tdb)
        if fr: lo = mid
        else: hi = mid
    _, g2m_lo, g2l_lo, _, g6_lo = test_case(1, [-lo, lo, lo, -lo], end_off=505, thresh_db=tdb)
    _, g2m_hi, g2l_hi, g3_hi, _ = test_case(1, [-hi, hi, hi, -hi], end_off=505, thresh_db=tdb)
    print(f"  Thresh={tdb:5.1f} dB (T={sc:.6f}):")
    print(f"    FROZEN  a={lo:.8f} (a/T={lo/sc:.6f}): g2_min={g2m_lo:.8f} g2_last={g2l_lo:.8f}")
    print(f"    DRAINED a={hi:.8f} (a/T={hi/sc:.6f}): g2_min={g2m_hi:.8f} g2_last={g2l_hi:.8f}")

print("\n=== 4. Test TP=0 with end_off=512 (single sample at off=511) and tiny excess ===")
for ratio in [1.0001, 1.001, 1.01, 1.05, 1.5, 2.0]:
    a = T_eff * ratio
    fr, g2m, g2l, g3m, g6m = test_case(0, [a], end_off=512)
    print(f"  TP=0 single sample at off=511 ratio={ratio:.4f}: g2_last={g2l:.8f} g3_min={g3m:.8f} g6_min={g6m:.8f} {'FROZEN!' if fr else 'drained'}")
