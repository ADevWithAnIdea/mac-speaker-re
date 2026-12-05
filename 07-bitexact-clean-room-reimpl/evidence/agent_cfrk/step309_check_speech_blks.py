import struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

for name, blks in [("speech_v100_Poff", [13, 23, 108, 124, 890]), ("stepped_pink_v100_Pdef", [1387, 1442, 1447])]:
    cap_dir = oracle.CAPTURES_DIR / name
    t3 = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
    lf_in = oracle.interleave([t3[0], t3[1]])
    # Check LF sat_only vs oracle!
    ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1)]
    ref_sat = oracle.run_box("ControlFreakLF", lf_in, 2, block_size=512, overrides=ov_sat)
    our_sat = Stage09ControlFreak.from_introspect("ControlFreakLF", enable_sat=True, enable_limiter=False).process_interleaved(lf_in, 2, 512)
    d_sat = sum(1 for a, b in zip(ref_sat, our_sat) if f2u(a) != f2u(b))
    # Check LF lim_only TP=0 vs oracle!
    ov_lim0 = [("ControlFreakLF", 14, 1), ("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 0)]
    ref_lim0 = oracle.run_box("ControlFreakLF", lf_in, 2, block_size=512, overrides=ov_lim0)
    our_lim0 = Stage09ControlFreak.from_introspect("ControlFreakLF", enable_sat=False, enable_limiter=True, true_peak=False).process_interleaved(lf_in, 2, 512)
    d_lim0 = sum(1 for a, b in zip(ref_lim0, our_lim0) if f2u(a) != f2u(b))
    print(f"=== {name} === sat_only diffs={d_sat} | lim_only TP=0 diffs={d_lim0}")
    if d_sat > 0:
        for b in range(len(lf_in)//1024):
            bd = sum(1 for i in range(b*1024, min((b+1)*1024, len(lf_in))) if f2u(ref_sat[i]) != f2u(our_sat[i]))
            if bd: print(f"  sat_only blk {b}: {bd} diffs")
    if d_lim0 > 0:
        for b in range(len(lf_in)//1024):
            bd = sum(1 for i in range(b*1024, min((b+1)*1024, len(lf_in))) if f2u(ref_lim0[i]) != f2u(our_lim0[i]))
            if bd: print(f"  lim_only TP=0 blk {b}: {bd} diffs")
