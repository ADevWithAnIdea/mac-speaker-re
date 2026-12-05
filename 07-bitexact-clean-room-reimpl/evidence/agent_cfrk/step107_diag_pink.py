import array, math, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

cap_dir = oracle.CAPTURES_DIR / "stepped_pink_v100_Pdef"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
cfrk_cap = oracle.read_f32(cap_dir / "09_ControlFreak.f32")
chs_in = oracle.deinterleave(tone3, 4)
chs_ref = oracle.deinterleave(cfrk_cap, 4)
n_frames = len(chs_in[0])
print(f"Total frames: {n_frames}")

s0 = 708096  # block 1383
s1 = 743936  # block 1453 (70 blocks)
sub = oracle.interleave([chs_in[0][s0:s1], chs_in[1][s0:s1]])
box = "ControlFreakLF"

# 1. Oracle tests on sub
o_full = oracle.run_box(box, sub, 2, block_size=512)
o_sat  = oracle.run_box(box, sub, 2, block_size=512, overrides=[(box, 14, 0)])
o_lim_of_sat = oracle.run_box(box, o_sat, 2, block_size=512, overrides=[(box, 16, 0)])
o_full_tp0 = oracle.run_box(box, sub, 2, block_size=512, overrides=[(box, 6, 0)])
o_lim_tp0_of_sat = oracle.run_box(box, o_sat, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, 0)])

# 2. Our model
m_full = Stage09ControlFreak.from_introspect(box).process_interleaved(sub, 2, 512)
m_full_tp0 = Stage09ControlFreak.from_introspect(box, true_peak=0).process_interleaved(sub, 2, 512)
m_lim_of_sat = Stage09ControlFreak.from_introspect(box, enable_sat=0).process_interleaved(o_sat, 2, 512)
m_lim_tp0_of_sat = Stage09ControlFreak.from_introspect(box, enable_sat=0, true_peak=0).process_interleaved(o_sat, 2, 512)

print("=== Oracle cross-checks ===")
print("  " + oracle.fmt_cmp("o_full vs o_lim(o_sat)", oracle.compare_f32(o_full, o_lim_of_sat)))
print("  " + oracle.fmt_cmp("o_full_tp0 vs o_lim_tp0(o_sat)", oracle.compare_f32(o_full_tp0, o_lim_tp0_of_sat)))

print("=== Model vs Oracle ===")
print("  " + oracle.fmt_cmp("o_full vs m_full", oracle.compare_f32(o_full, m_full)))
print("  " + oracle.fmt_cmp("o_full_tp0 vs m_full_tp0", oracle.compare_f32(o_full_tp0, m_full_tp0)))
print("  " + oracle.fmt_cmp("o_lim(o_sat) vs m_lim(o_sat)", oracle.compare_f32(o_lim_of_sat, m_lim_of_sat)))
print("  " + oracle.fmt_cmp("o_lim_tp0(o_sat) vs m_lim_tp0", oracle.compare_f32(o_lim_tp0_of_sat, m_lim_tp0_of_sat)))

# Per-block diff scan
print("\n=== Per-block diff scan (blocks with max_abs > 1e-6) ===")
n_blk = (s1 - s0) // 512
for b in range(n_blk):
    i0, i1 = b * 1024, (b + 1) * 1024
    gblk = (s0 // 512) + b
    d_fm = max(abs(o_full[i] - m_full[i]) for i in range(i0, i1))
    d_fs = max(abs(o_full[i] - o_lim_of_sat[i]) for i in range(i0, i1))
    d_tp0 = max(abs(o_full_tp0[i] - m_full_tp0[i]) for i in range(i0, i1))
    d_los = max(abs(o_lim_of_sat[i] - m_lim_of_sat[i]) for i in range(i0, i1))
    pk_in = max(abs(sub[i]) for i in range(i0, i1))
    pk_sat = max(abs(o_sat[i]) for i in range(i0, i1))
    if d_fm > 1e-6 or d_fs > 1e-6 or d_tp0 > 1e-6 or d_los > 1e-6:
        ratios = [o_full[i] / m_full[i] for i in range(i0, i1) if abs(m_full[i]) > 0.05]
        r_min = min(ratios) if ratios else 0.0
        r_max = max(ratios) if ratios else 0.0
        print(f"  blk {gblk} (loc {b:2d}, fr {s0+b*512}..{s0+(b+1)*512-1}): pk_in={pk_in:.4f} pk_sat={pk_sat:.4f} | fm={d_fm:.3e} fs={d_fs:.3e} tp0={d_tp0:.3e} los={d_los:.3e} | r=[{r_min:.6f},{r_max:.6f}]")
