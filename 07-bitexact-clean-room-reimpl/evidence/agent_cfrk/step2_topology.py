"""Step 2: Exact topology, impulse responses, and block-size forensics for ControlFreak."""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def make_impulse(n_frames=512, pos=100, amp=2.0**-10):
    buf = array.array("f", [0.0] * (n_frames * 2))
    buf[pos * 2] = amp
    return buf

print("=== 1. QUIET IMPULSE AT pos=100 (amp=2^-10) ACROSS ALL (lim, sat, os, de) ===")
imp = make_impulse(512, pos=100, amp=2.0**-10)
box = "ControlFreakHF"
for lim in [0, 1]:
    for sat in [0, 1]:
        for os_mode in [0, 1]:
            for de in [0, 12]:
                ov = [(box, 14, lim), (box, 16, sat), (box, 1, os_mode), (box, 19, de)]
                out = oracle.run_box(box, imp, in_ch=2, block_size=512, overrides=ov)
                ch0 = [out[i*2] / (2.0**-10) for i in range(512)]
                nz_idx = [i for i, v in enumerate(ch0) if v != 0.0]
                if nz_idx:
                    pk_i = max(nz_idx, key=lambda i: abs(ch0[i]))
                    print(f"  lim={lim} sat={sat} os={os_mode} de={de:2d}: fnz={nz_idx[0]:3d} lnz={nz_idx[-1]:3d} nz={len(nz_idx):3d} pk={pk_i:3d} pk_val={ch0[pk_i]:.8f}")

print("\n=== 2. INSPECT IR OF (lim=0, sat=1, os=1, de=0) AT pos=100 ===")
out_os = oracle.run_box(box, imp, in_ch=2, block_size=512, overrides=[(box, 14, 0), (box, 16, 1), (box, 1, 1), (box, 19, 0)])
h_os = [out_os[i*2] / (2.0**-10) for i in range(512)]
for i in range(95, 160):
    if h_os[i] != 0.0:
        print(f"  lag {i-100:3d} (idx {i:3d}): {h_os[i]:+.10f}")

print("\n=== 3. INSPECT IR OF (lim=0, sat=1, os=0, de=12) AND (lim=1, sat=1, os=0, de=12) ===")
for lim in [0, 1]:
    out_de = oracle.run_box(box, imp, in_ch=2, block_size=512, overrides=[(box, 14, lim), (box, 16, 1), (box, 1, 0), (box, 19, 12)])
    h_de = [out_de[i*2] / (2.0**-10) for i in range(512)]
    nz_idx = [i for i, v in enumerate(h_de) if v != 0.0]
    print(f"  lim={lim} sat=1 os=0 de=12: fnz={nz_idx[0]} lnz={nz_idx[-1]} nz={len(nz_idx)}")
    for i in nz_idx[:15]:
        print(f"    lag {i-100:3d}: {h_de[i]:+.10f}")

print("\n=== 4. INSPECT lim_only GAIN ON CONSTANT QUIET DC & BLOCK-SIZE DIFF ===")
# Run constant DC 0.01 through lim_only with bs=512 vs bs=256
dc = array.array("f", [0.01] * (2048 * 2))
o512 = oracle.run_box("ControlFreakLF", dc, in_ch=2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)])
o256 = oracle.run_box("ControlFreakLF", dc, in_ch=2, block_size=256, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)])
print("  DC 0.01 lim_only 512 vs 256:", oracle.fmt_cmp("dc", oracle.compare_f32(o512, o256)))
print("  First 35 frames (ch0 / 0.01) bs=512:")
for i in range(20, 40):
    print(f"    f={i:4d}: o512={o512[i*2]:.10f} (ratio={o512[i*2]/0.01:.10f}) o256={o256[i*2]:.10f}")
# Find where o512 != o256
diff_frames = [i for i in range(2048) if o512[i*2] != o256[i*2]]
print(f"  diff_frames count={len(diff_frames)}, first 10={diff_frames[:10]}, last 10={diff_frames[-10:]}")
for i in diff_frames[:5]:
    print(f"    f={i:4d}: o512={o512[i*2]:.10f} (ratio={o512[i*2]/0.01:.10f}) o256={o256[i*2]:.10f} (ratio={o256[i*2]/0.01:.10f})")
print(f"    f=1000: o512={o512[1000*2]:.10f} (ratio={o512[1000*2]/0.01:.10f}) o256={o256[1000*2]:.10f}")
print(f"    f=1500: o512={o512[1500*2]:.10f} (ratio={o512[1500*2]/0.01:.10f}) o256={o256[1500*2]:.10f}")

print("\n=== 5. INSPECT sat_only_os0 BLOCK-SIZE DIFF ON ControlFreakLF ===")
# Test DC steps / loud DC on sat_only_os0 with Max saturation = 1 vs 6
for max_sat in [1.0, 6.0]:
    sig = array.array("f", [0.0] * (2048 * 2))
    for i in range(2048):
        val = 0.01 if i < 600 else 0.8
        sig[i*2] = val
        sig[i*2+1] = val
    ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 17, max_sat)]
    s512 = oracle.run_box("ControlFreakLF", sig, in_ch=2, block_size=512, overrides=ov)
    s256 = oracle.run_box("ControlFreakLF", sig, in_ch=2, block_size=256, overrides=ov)
    print(f"  step 0.01->0.8 at f=600, max_sat={max_sat}:", oracle.fmt_cmp("512v256", oracle.compare_f32(s512, s256)))
    for i in [599, 600, 601, 605, 650, 767, 768, 769, 1023, 1024, 1025, 1500]:
        print(f"    f={i:4d}: s512={s512[i*2]:.9f} s256={s256[i*2]:.9f} diff={s512[i*2]-s256[i*2]:+.3e}")
