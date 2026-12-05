"""Step 38: Pinpoint (A) HF os=1 5.2e-5 error after frame 65536, (B) LOUD multi-tone 2.55e-2 error,
and (C) LF lim_only TP=0 768-sample idle-block diff at 194560."""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
hf_in = oracle.interleave([chs_in[2], chs_in[3]])
lf_in = oracle.interleave([chs_in[0], chs_in[1]])

print("=== A. LOCATE HF sat_only os=1 de=0 5.2e-5 ERROR ON FULL system_sounds ===")
ov_hf_os = [("ControlFreakHF", 14, 0), ("ControlFreakHF", 19, 0)]
ref = oracle.run_box("ControlFreakHF", hf_in, 2, block_size=512, overrides=ov_hf_os)
st = Stage09ControlFreak.from_introspect("ControlFreakHF", enable_limiter=0, deesser_strength=0.0)
pred = st.process_interleaved(hf_in, 2, block_size=512)
worst_i = max(range(len(ref)), key=lambda i: abs(ref[i] - pred[i]))
print(f"  worst idx={worst_i} (frame={worst_i//2}, ch={worst_i%2}): ref={ref[worst_i]:+.8f} pred={pred[worst_i]:+.8f} diff={ref[worst_i]-pred[worst_i]:+.3e}")
f0 = worst_i // 2
for f in range(max(0, f0 - 5), min(len(ref)//2, f0 + 6)):
    print(f"    f={f:6d}: in={hf_in[f*2]:+.6f} ref={ref[f*2]:+.8f} pred={pred[f*2]:+.8f} diff={ref[f*2]-pred[f*2]:+.3e}")
# Check ALL frames where |ref - pred| > 1e-6
bad_frames = [f for f in range(len(ref)//2) if abs(ref[f*2] - pred[f*2]) > 1e-6 or abs(ref[f*2+1] - pred[f*2+1]) > 1e-6]
print(f"  Total frames with err > 1e-6: {len(bad_frames)}, range=[{bad_frames[0]}..{bad_frames[-1]}]")

print("\n=== B. ISOLATE LOUD MULTI-TONE 2.55e-2 ERROR (sat_only vs lim_only) ===")
N_syn = 16384
loud = array.array("f", [0.0] * (N_syn * 2))
for i in range(N_syn):
    env = 0.05 if i < 2048 else (1.5 if i < 8192 else 0.3)
    vL = env * (0.5*math.sin(2*math.pi*211*i/48000) + 0.3*math.sin(2*math.pi*3117*i/48000) + 0.2*math.sin(2*math.pi*9973*i/48000))
    vR = env * (0.5*math.sin(2*math.pi*211*i/48000 + 0.7) + 0.3*math.sin(2*math.pi*3117*i/48000 - 0.5) + 0.2*math.sin(2*math.pi*9973*i/48000 + 1.1))
    loud[i*2] = vL; loud[i*2+1] = vR

for label, box, ov, kw in [
    ("LF lim_only TP=0", "ControlFreakLF", [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 0)], dict(enable_sat=0, true_peak=0)),
    ("LF lim_only TP=1", "ControlFreakLF", [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)], dict(enable_sat=0, true_peak=1)),
    ("LF sat_only MS=1", "ControlFreakLF", [("ControlFreakLF", 14, 0)], dict(enable_limiter=0)),
    ("LF sat_only MS=20", "ControlFreakLF", [("ControlFreakLF", 14, 0), ("ControlFreakLF", 17, 20.0)], dict(enable_limiter=0, max_sat_db=20.0)),
    ("HF sat_only os=0 de=0", "ControlFreakHF", [("ControlFreakHF", 14, 0), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 0)], dict(enable_limiter=0, os_mode=0, deesser_strength=0.0)),
    ("HF sat_only os=1 de=0", "ControlFreakHF", [("ControlFreakHF", 14, 0), ("ControlFreakHF", 19, 0)], dict(enable_limiter=0, deesser_strength=0.0)),
    ("HF sat_only os=0 de=12", "ControlFreakHF", [("ControlFreakHF", 14, 0), ("ControlFreakHF", 1, 0)], dict(enable_limiter=0, os_mode=0)),
]:
    r = oracle.run_box(box, loud, 2, block_size=512, overrides=ov)
    p = Stage09ControlFreak.from_introspect(box, **kw).process_interleaved(loud, 2, block_size=512)
    print("  " + oracle.fmt_cmp(label, oracle.compare_f32(r, p)))

print("\n=== C. CHECK LF lim_only TP=0 DIFF AT 194560 (FRAME 97280) ===")
ov_tp0 = [("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 0)]
r0 = oracle.run_box("ControlFreakLF", lf_in, 2, block_size=512, overrides=ov_tp0)
p0 = Stage09ControlFreak.from_introspect("ControlFreakLF", enable_sat=0, true_peak=0).process_interleaved(lf_in, 2, block_size=512)
diff_blks = sorted(set((i // 2) // 512 for i in range(len(r0)) if r0[i] != p0[i]))
print(f"  Diff blocks in LF lim_only TP=0: {diff_blks}")
for b in diff_blks:
    st_f = b * 512
    cnt = sum(1 for i in range(st_f*2, (st_f+512)*2) if r0[i] != p0[i])
    print(f"    blk {b} (frames {st_f}..{st_f+511}): {cnt} sample diffs")
