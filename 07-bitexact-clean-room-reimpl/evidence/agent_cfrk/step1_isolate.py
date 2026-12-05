"""Step 1: Sub-block isolation for ControlFreakLF and ControlFreakHF."""
import array
import math
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def make_impulse(n_frames=512, pos=0, amp=1.0, stereo_same=False):
    buf = array.array("f", [0.0] * (n_frames * 2))
    buf[pos * 2] = amp
    if stereo_same:
        buf[pos * 2 + 1] = amp
    return buf

def find_first_nonzero(buf, n_ch=2, ch=0):
    for i in range(len(buf) // n_ch):
        v = buf[i * n_ch + ch]
        if v != 0.0:
            return i, v
    return None, 0.0

def find_peak(buf, n_ch=2, ch=0):
    best_i, best_v = 0, 0.0
    for i in range(len(buf) // n_ch):
        v = buf[i * n_ch + ch]
        if abs(v) > abs(best_v):
            best_i, best_v = i, v
    return best_i, best_v

print("=== 1. LATENCY & BYPASS / SUB-BLOCK MATRIX (quiet impulse 2^-10) ===")
imp = make_impulse(512, pos=0, amp=2.0**-10, stereo_same=False)
for box in ["ControlFreakLF", "ControlFreakHF"]:
    print(f"\n--- {box} ---")
    configs = [
        ("stock", []),
        ("all_off (lim=0,sat=0,os=0,de=0,ig=0,og=0)", [(box, 14, 0), (box, 16, 0), (box, 1, 0), (box, 19, 0), (box, 11, 0), (box, 15, 0)]),
        ("all_off_keep_os (lim=0,sat=0,de=0)", [(box, 14, 0), (box, 16, 0), (box, 19, 0)]),
        ("lim_only (lim=1,sat=0,os=0,de=0)", [(box, 14, 1), (box, 16, 0), (box, 1, 0), (box, 19, 0)]),
        ("lim_only_keep_os (lim=1,sat=0,de=0)", [(box, 14, 1), (box, 16, 0), (box, 19, 0)]),
        ("sat_only_os0 (lim=0,sat=1,os=0,de=0)", [(box, 14, 0), (box, 16, 1), (box, 1, 0), (box, 19, 0)]),
        ("sat_only_keep_os (lim=0,sat=1,de=0)", [(box, 14, 0), (box, 16, 1), (box, 19, 0)]),
        ("deesser_only (lim=0,sat=0,os=0,de=12)", [(box, 14, 0), (box, 16, 0), (box, 1, 0), (box, 19, 12)]),
        ("lim_plus_de (lim=1,sat=0,os=0,de=12)", [(box, 14, 1), (box, 16, 0), (box, 1, 0), (box, 19, 12)]),
    ]
    for label, ov in configs:
        out = oracle.run_box(box, imp, in_ch=2, block_size=512, overrides=ov)
        fnz_i, fnz_v = find_first_nonzero(out, 2, 0)
        pk_i, pk_v = find_peak(out, 2, 0)
        r_pk_i, r_pk_v = find_peak(out, 2, 1)
        ratio = pk_v / (2.0**-10)
        # Count non-zero samples in ch0
        nz = sum(1 for i in range(512) if out[i*2] != 0.0)
        print(f"  {label:42s}: fnz={fnz_i} pk={pk_i} pk_ratio={ratio:.8f} nz={nz} R_pk={r_pk_v:.2e}")

print("\n=== 2. SYSTEM_SOUNDS_V100 ISOLATION & BLOCK-SIZE SENSITIVITY ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
cfrk_ref = oracle.read_f32(cap_dir / "09_ControlFreak.f32")
chs_in = oracle.deinterleave(tone3, 4)
chs_ref = oracle.deinterleave(cfrk_ref, 4)

# Take first 48000 frames (1 second) or find where loud peaks are
n_frames = len(chs_in[0])
print(f"system_sounds total frames: {n_frames}")
for c in range(4):
    mx = max(abs(x) for x in chs_in[c])
    print(f"  08_Tone3 ch{c} max_abs = {mx:.6f} ({20*math.log10(mx+1e-30):.2f} dBFS)")

lf_in = oracle.interleave([chs_in[0], chs_in[1]])
hf_in = oracle.interleave([chs_in[2], chs_in[3]])
lf_ref = oracle.interleave([chs_ref[0], chs_ref[1]])
hf_ref = oracle.interleave([chs_ref[2], chs_ref[3]])

# Verify run_box reproduces captured 09_ControlFreak.f32 bit-exact
lf_box = oracle.run_box("ControlFreakLF", lf_in, in_ch=2, block_size=512)
hf_box = oracle.run_box("ControlFreakHF", hf_in, in_ch=2, block_size=512)
print("Check run_box vs capture 09_ControlFreak.f32:")
print(" ", oracle.fmt_cmp("LF", oracle.compare_f32(lf_ref, lf_box)))
print(" ", oracle.fmt_cmp("HF", oracle.compare_f32(hf_ref, hf_box)))

# Sub-slice around peak activity for fast block-size probing (e.g. first 65536 frames)
N = min(65536, n_frames)
lf_sub = lf_in[:N*2]
hf_sub = hf_in[:N*2]

for box, sig in [("ControlFreakLF", lf_sub), ("ControlFreakHF", hf_sub)]:
    print(f"\n--- Block-size 512 vs 256 & 512 vs 1 (first 8192) on {box} ---")
    sub_configs = [
        ("stock", []),
        ("lim_only (sat=0,os=0,de=0)", [(box, 16, 0), (box, 1, 0), (box, 19, 0)]),
        ("lim_tp0 (sat=0,os=0,de=0,tp=0)", [(box, 16, 0), (box, 1, 0), (box, 19, 0), (box, 6, 0)]),
        ("sat_only_os0 (lim=0,sat=1,os=0,de=0)", [(box, 14, 0), (box, 16, 1), (box, 1, 0), (box, 19, 0)]),
        ("sat_only_keep_os (lim=0,sat=1,de=0)", [(box, 14, 0), (box, 16, 1), (box, 19, 0)]),
        ("no_deesser (de=0)", [(box, 19, 0)]),
    ]
    stock_512 = oracle.run_box(box, sig, in_ch=2, block_size=512)
    for label, ov in sub_configs:
        o512 = oracle.run_box(box, sig, in_ch=2, block_size=512, overrides=ov)
        o256 = oracle.run_box(box, sig, in_ch=2, block_size=256, overrides=ov)
        print("  " + oracle.fmt_cmp(f"{label} (512 vs 256)", oracle.compare_f32(o512, o256)))
        if label == "no_deesser (de=0)":
            print("  " + oracle.fmt_cmp("stock vs de=0 (512)", oracle.compare_f32(stock_512, o512)))
