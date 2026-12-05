import array, math, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

cap_dir = oracle.CAPTURES_DIR / "stepped_pink_v100_Pdef"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)

s0 = 708096  # block 1383
s1 = 743936  # block 1453 (70 blocks)
sub = oracle.interleave([chs_in[0][s0:s1], chs_in[1][s0:s1]])
box = "ControlFreakLF"

o_sat = oracle.run_box(box, sub, 2, block_size=512, overrides=[(box, 14, 0)])
o_lim = oracle.run_box(box, o_sat, 2, block_size=512, overrides=[(box, 16, 0)])
m_lim = Stage09ControlFreak.from_introspect(box, enable_sat=0).process_interleaved(o_sat, 2, 512)

def inspect_range(title, b_start, b_end):
    print(f"\n=== {title} (local blocks {b_start}..{b_end}, global {(s0//512)+b_start}..{(s0//512)+b_end}) ===")
    for b in range(b_start, b_end + 1):
        f0, f1 = b * 512, (b + 1) * 512
        pk = max(max(abs(o_sat[2*f]), abs(o_sat[2*f+1])) for f in range(f0, f1))
        # Find where o_lim or m_lim differs from delayed o_sat (delay=24)
        o_gains = []
        m_gains = []
        diffs = []
        for f in range(f0, f1):
            if f < 24:
                continue
            inL, inR = o_sat[2*(f-24)], o_sat[2*(f-24)+1]
            oL, oR = o_lim[2*f], o_lim[2*f+1]
            mL, mR = m_lim[2*f], m_lim[2*f+1]
            # gain estimate from larger channel
            if abs(inL) >= abs(inR) and abs(inL) > 1e-4:
                go = oL / inL
                gm = mL / inL
            elif abs(inR) > 1e-4:
                go = oR / inR
                gm = mR / inR
            else:
                continue
            o_gains.append((f - f0, go))
            m_gains.append((f - f0, gm))
            if abs(oL - mL) > 1e-5 or abs(oR - mR) > 1e-5:
                diffs.append((f - f0, go, gm, max(abs(oL - mL), abs(oR - mR))))
        min_go = min((g for _, g in o_gains), default=1.0)
        min_gm = min((g for _, g in m_gains), default=1.0)
        print(f"  loc {b:2d} (gblk {(s0//512)+b}): pk_sat={pk:.5f} | min_g_oracle={min_go:.6f} min_g_model={min_gm:.6f} | n_big_diff={len(diffs)}")
        if diffs:
            print(f"    diff frame offsets in block: {diffs[0][0]}..{diffs[-1][0]} (count {len(diffs)})")
            for idx in [0, len(diffs)//4, len(diffs)//2, 3*len(diffs)//4, len(diffs)-1]:
                off, go, gm, err = diffs[idx]
                print(f"      off={off:3d}: g_oracle={go:.6f} g_model={gm:.6f} err={err:.4e}")

inspect_range("Cluster 2", 44, 48)
inspect_range("Cluster 3", 58, 61)
inspect_range("Cluster 5", 63, 68)
