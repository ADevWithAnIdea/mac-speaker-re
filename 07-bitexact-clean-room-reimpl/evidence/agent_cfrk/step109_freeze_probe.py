import array, math, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

cap_dir = oracle.CAPTURES_DIR / "stepped_pink_v100_Pdef"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)

s0 = 708096
s1 = 743936
sub = oracle.interleave([chs_in[0][s0:s1], chs_in[1][s0:s1]])
box = "ControlFreakLF"

o_sat = oracle.run_box(box, sub, 2, block_size=512, overrides=[(box, 14, 0)])
o_lim = oracle.run_box(box, o_sat, 2, block_size=512, overrides=[(box, 16, 0)])
m_lim = Stage09ControlFreak.from_introspect(box, enable_sat=0).process_interleaved(o_sat, 2, 512)

# Check exact gain curves at end of loc 45, start of loc 46, start of loc 59, end of loc 59, start of loc 60, end of loc 64, start of loc 65
def show_boundary(name, b):
    print(f"\n=== Boundary around block loc {b} (gblk {(s0//512)+b}) ===")
    for blk in [b - 1, b]:
        f0 = blk * 512
        pk = max(max(abs(o_sat[2*f]), abs(o_sat[2*f+1])) for f in range(f0, f0 + 512))
        print(f"  loc {blk}: pk_sat={pk:.6f}")
        # last 30 of b-1 or first 30 of b
        rng = range(470, 512) if blk == b - 1 else range(0, 90)
        vals = []
        for off in rng:
            f = f0 + off
            inL, inR = o_sat[2*(f-24)], o_sat[2*(f-24)+1]
            oL, oR = o_lim[2*f], o_lim[2*f+1]
            mL, mR = m_lim[2*f], m_lim[2*f+1]
            if abs(inL) >= abs(inR) and abs(inL) > 1e-4:
                go, gm = oL / inL, mL / inL
            elif abs(inR) > 1e-4:
                go, gm = oR / inR, mR / inR
            else:
                go, gm = 1.0, 1.0
            if go < 0.99999 or gm < 0.99999:
                vals.append((off, go, gm))
        print(f"    active samples in window ({len(vals)}): first={vals[:5]} ... last={vals[-5:]}")

show_boundary("45->46", 46)
show_boundary("58->59", 59)
show_boundary("59->60", 60)
show_boundary("64->65", 65)

# Also compare o_lim[loc 59, off=0..78] gain against m_lim[loc 46, off=0..78] gain!
print("\n=== Direct gain comparison: oracle(loc 59, off=0..85) vs model(loc 46, off=0..85) ===")
max_gdiff = 0.0
for off in range(85):
    f59 = 59 * 512 + off
    inL, inR = o_sat[2*(f59-24)], o_sat[2*(f59-24)+1]
    go59 = (o_lim[2*f59] / inL) if abs(inL) >= abs(inR) else (o_lim[2*f59+1] / inR)
    f46 = 46 * 512 + off
    inL2, inR2 = o_sat[2*(f46-24)], o_sat[2*(f46-24)+1]
    gm46 = (m_lim[2*f46] / inL2) if abs(inL2) >= abs(inR2) else (m_lim[2*f46+1] / inR2)
    max_gdiff = max(max_gdiff, abs(go59 - gm46))
    if off in (0, 1, 2, 10, 20, 40, 60, 75, 76, 77, 78, 79):
        print(f"  off={off:2d}: g_oracle(59)={go59:.8f}  g_model(46)={gm46:.8f}  diff={abs(go59-gm46):.3e}")
print(f"  max |g_oracle(59) - g_model(46)| over 0..84 = {max_gdiff:.3e}")

# Also check if there is ANY peak in loc 47..58!
print("\n=== Blocks loc 45..66 summary ===")
for b in range(45, 67):
    f0 = b * 512
    pk = max(max(abs(o_sat[2*f]), abs(o_sat[2*f+1])) for f in range(f0, f0 + 512))
    # check if oracle ever differed from delayed o_sat (gain != 1)
    n_lt1_o = 0
    n_lt1_m = 0
    min_go = 1.0
    min_gm = 1.0
    for off in range(512):
        f = f0 + off
        inL, inR = o_sat[2*(f-24)], o_sat[2*(f-24)+1]
        oL, oR = o_lim[2*f], o_lim[2*f+1]
        mL, mR = m_lim[2*f], m_lim[2*f+1]
        if abs(inL) >= abs(inR) and abs(inL) > 1e-4:
            go, gm = oL / inL, mL / inL
        elif abs(inR) > 1e-4:
            go, gm = oR / inR, mR / inR
        else:
            continue
        if go < 0.999999: n_lt1_o += 1
        if gm < 0.999999: n_lt1_m += 1
        if go < min_go: min_go = go
        if gm < min_gm: min_gm = gm
    print(f"  loc {b:2d} (gblk {(s0//512)+b}): pk_sat={pk:.6f} | o_lt1={n_lt1_o:3d} (min={min_go:.6f}) | m_lt1={n_lt1_m:3d} (min={min_gm:.6f})")
