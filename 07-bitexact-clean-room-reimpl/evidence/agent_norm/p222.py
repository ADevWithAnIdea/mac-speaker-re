import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

DC = 1.0 / 65536.0
x_dc = array.array("f", [DC] * (2 * 512))

print("=== 1. CHECK L=-29.0 AND L=-11.5 ACROSS bs = 1, 4, 8, 512 ===")
for L in (-29.0, -28.65, -18.0, -11.95, -11.5):
    parts = []
    for bs in (1, 4, 8, 512):
        ref = oracle.run_box("Norm", x_dc, 2, block_size=bs, overrides=[("Norm", 28, float(L))])
        pred = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=float(L)).process_interleaved(x_dc, 2, bs)
        r = oracle.compare_f32(ref, pred)
        parts.append(f"bs{bs:3d}={r['max_ulp']:2d}u")
    print(f"  L={L:6.2f}: " + " | ".join(parts))

print("\n=== 2. CHECK IF ERROR IS AT SAMPLE 144 (g_init!) OR CHANGES FROM 144->511 (u!) ===")
for L in (-29.0, -28.65, -11.95, -11.5):
    ref = oracle.run_box("Norm", x_dc, 2, block_size=1, overrides=[("Norm", 28, float(L))])
    pred = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=float(L)).process_interleaved(x_dc, 2, 1)
    def ulp(a, b):
        return struct.unpack("<i", struct.pack("<f", b))[0] - struct.unpack("<i", struct.pack("<f", a))[0]
    u144 = ulp(ref[2*144], pred[2*144])
    u200 = ulp(ref[2*200], pred[2*200])
    u511 = ulp(ref[2*511], pred[2*511])
    print(f"  L={L:6.2f} (bs=1): ulp(prd-ora) @144={u144:+d} @200={u200:+d} @511={u511:+d} | ora@511={ref[2*511]/DC:.8f} prd@511={pred[2*511]/DC:.8f}")

print("\n=== 3. ULTRA-FINE 0.01 dB SCAN OF err_ulp(prd - ora) AT bs=1 ON [-29.10..-28.55] AND [-12.00..-11.40] ===")
def ulp(a, b):
    return struct.unpack("<i", struct.pack("<f", b))[0] - struct.unpack("<i", struct.pack("<f", a))[0]

for lo, hi in [(-29.10, -28.55), (-12.00, -11.40)]:
    print(f"--- [{lo} .. {hi}] step 0.01 dB (bs=1) ---")
    n_pts = int(round((hi - lo) / 0.01)) + 1
    row = []
    for k in range(n_pts):
        L = round(lo + 0.01 * k, 4)
        ref = oracle.run_box("Norm", x_dc, 2, block_size=1, overrides=[("Norm", 28, float(L))])
        pred = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=float(L)).process_interleaved(x_dc, 2, 1)
        du = ulp(ref[2*511], pred[2*511])
        row.append(f"{L:6.2f}:{du:+2d}")
        if len(row) == 10:
            print("  " + " ".join(row))
            row = []
    if row:
        print("  " + " ".join(row))
