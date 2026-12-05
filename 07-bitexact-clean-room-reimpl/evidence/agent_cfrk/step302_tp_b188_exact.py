import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def ulp(a, b):
    ua, ub = f2u(a), f2u(b)
    ia = (0x80000000 - ua) if (ua & 0x80000000) else ua
    ib = (0x80000000 - ub) if (ub & 0x80000000) else ub
    return ia - ib

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
lf_in = oracle.interleave([tone3[0], tone3[1]])
cfrk_cap = oracle.deinterleave(oracle.read_f32(cap_dir / "09_ControlFreak.f32"), 4)
lf_cap = oracle.interleave([cfrk_cap[0], cfrk_cap[1]])

lf_st = Stage09ControlFreak.from_introspect("ControlFreakLF")
lf_ours = lf_st.process_interleaved(lf_in, 2, 512)
diffs = []
for i in range(len(lf_cap)):
    if f2u(lf_ours[i]) != f2u(lf_cap[i]):
        diffs.append((i // 2, i % 2, lf_cap[i], lf_ours[i], ulp(lf_ours[i], lf_cap[i])))
print(f"LF FULL STOCK diffs: {len(diffs)}/{len(lf_cap)}")
by_blk = {}
for fr, ch, refv, ourv, u in diffs:
    by_blk.setdefault(fr // 512, []).append((fr, ch, refv, ourv, u))
for b, lst in sorted(by_blk.items()):
    print(f"  blk {b}: {len(lst)} diffs, frames {lst[0][0]}..{lst[-1][0]}, max_ulp={max(abs(x[4]) for x in lst)}")

# Now run LF lim_only TP=1 on blk 187..190 (frames 95744..97792)
ov_lim = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 14, 1), ("ControlFreakLF", 12, 1)]
sub_in = lf_in[187*512*2 : 190*512*2]
sub_ref = oracle.run_box("ControlFreakLF", sub_in, 2, block_size=512, overrides=ov_lim)
sub_ours = Stage09ControlFreak.from_introspect("ControlFreakLF", enable_sat=False, enable_limiter=True, true_peak=True).process_interleaved(sub_in, 2, 512)
sdiffs = []
for i in range(len(sub_ref)):
    if f2u(sub_ours[i]) != f2u(sub_ref[i]):
        sdiffs.append((187*512 + i // 2, i % 2, sub_ref[i], sub_ours[i], ulp(sub_ours[i], sub_ref[i])))
print(f"\nSub blk 187..189 LF lim_only TP=1 diffs: {len(sdiffs)}")
if sdiffs:
    # Split into contiguous clusters
    clusters = [[sdiffs[0]]]
    for x in sdiffs[1:]:
        if x[0] - clusters[-1][-1][0] > 5:
            clusters.append([x])
        else:
            clusters[-1].append(x)
    for ci, cl in enumerate(clusters):
        print(f"  cluster {ci}: len={len(cl)}, frames {cl[0][0]}..{cl[-1][0]}, first ulp={cl[0][4]}, max_ulp={max(abs(x[4]) for x in cl)}")
        for x in cl[:4]:
            print(f"    fr={x[0]} ch={x[1]} ref={x[2]:+.8f} ours={x[3]:+.8f} ulp={x[4]:+d}")
