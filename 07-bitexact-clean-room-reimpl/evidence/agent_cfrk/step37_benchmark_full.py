"""Step 37: Full benchmark of Stage09ControlFreak across all sub-blocks and full system_sounds_v100."""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
cfrk_cap = oracle.read_f32(cap_dir / "09_ControlFreak.f32")
chs_in = oracle.deinterleave(tone3, 4)
chs_ref = oracle.deinterleave(cfrk_cap, 4)

lf_in = oracle.interleave([chs_in[0], chs_in[1]])
hf_in = oracle.interleave([chs_in[2], chs_in[3]])
lf_cap = oracle.interleave([chs_ref[0], chs_ref[1]])
hf_cap = oracle.interleave([chs_ref[2], chs_ref[3]])

print("=== 1. FULL system_sounds_v100 (613,134 frames = 1,226,268 samples) STOCK COMBINED ===")
lf_stage = Stage09ControlFreak.from_introspect("ControlFreakLF")
hf_stage = Stage09ControlFreak.from_introspect("ControlFreakHF")
lf_pred = lf_stage.process_interleaved(lf_in, 2, block_size=512)
hf_pred = hf_stage.process_interleaved(hf_in, 2, block_size=512)
print("  " + oracle.fmt_cmp("ControlFreakLF FULL (bs=512)", oracle.compare_f32(lf_cap, lf_pred)))
print("  " + oracle.fmt_cmp("ControlFreakHF FULL (bs=512)", oracle.compare_f32(hf_cap, hf_pred)))

# Also check bs=256 on first 65536 frames!
N64 = 65536
lf_256_ref = oracle.run_box("ControlFreakLF", lf_in[:N64*2], 2, block_size=256)
hf_256_ref = oracle.run_box("ControlFreakHF", hf_in[:N64*2], 2, block_size=256)
lf_stage.reset(); hf_stage.reset()
lf_256_pred = lf_stage.process_interleaved(lf_in[:N64*2], 2, block_size=256)
hf_256_pred = hf_stage.process_interleaved(hf_in[:N64*2], 2, block_size=256)
print("  " + oracle.fmt_cmp("ControlFreakLF 64k  (bs=256)", oracle.compare_f32(lf_256_ref, lf_256_pred)))
print("  " + oracle.fmt_cmp("ControlFreakHF 64k  (bs=256)", oracle.compare_f32(hf_256_ref, hf_256_pred)))

print("\n=== 2. SUB-BLOCK BY SUB-BLOCK BREAKDOWN ON system_sounds_v100 ===")
# LF sub-blocks on FULL 613,134 frames!
lf_sub_tests = [
    ("LF lim_only TP=0 (FULL)", [( "ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 0)], dict(enable_sat=0, true_peak=0)),
    ("LF lim_only TP=1 (FULL)", [( "ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)], dict(enable_sat=0, true_peak=1)),
    ("LF sat_only os=0 (FULL)", [( "ControlFreakLF", 14, 0)], dict(enable_limiter=0)),
]
for label, ov, kw in lf_sub_tests:
    ref = oracle.run_box("ControlFreakLF", lf_in, 2, block_size=512, overrides=ov)
    st = Stage09ControlFreak.from_introspect("ControlFreakLF", **kw)
    pred = st.process_interleaved(lf_in, 2, block_size=512)
    print("  " + oracle.fmt_cmp(label, oracle.compare_f32(ref, pred)))

# HF sub-blocks on FULL 613,134 frames!
hf_sub_tests = [
    ("HF lim_only TP=0 (FULL)", [("ControlFreakHF", 16, 0), ("ControlFreakHF", 6, 0)], dict(enable_sat=0, true_peak=0)),
    ("HF lim_only TP=1 (FULL)", [("ControlFreakHF", 16, 0), ("ControlFreakHF", 6, 1)], dict(enable_sat=0, true_peak=1)),
    ("HF sat_only os=0 de=0 (FULL)", [("ControlFreakHF", 14, 0), ("ControlFreakHF", 1, 0), ("ControlFreakHF", 19, 0)], dict(enable_limiter=0, os_mode=0, deesser_strength=0.0)),
    ("HF sat_only os=0 de=12 (FULL)", [("ControlFreakHF", 14, 0), ("ControlFreakHF", 1, 0)], dict(enable_limiter=0, os_mode=0)),
    ("HF sat_only os=1 de=0 (FULL)", [("ControlFreakHF", 14, 0), ("ControlFreakHF", 19, 0)], dict(enable_limiter=0, deesser_strength=0.0)),
    ("HF sat_only os=1 de=12 (FULL)", [("ControlFreakHF", 14, 0)], dict(enable_limiter=0)),
]
for label, ov, kw in hf_sub_tests:
    ref = oracle.run_box("ControlFreakHF", hf_in, 2, block_size=512, overrides=ov)
    st = Stage09ControlFreak.from_introspect("ControlFreakHF", **kw)
    pred = st.process_interleaved(hf_in, 2, block_size=512)
    print("  " + oracle.fmt_cmp(label, oracle.compare_f32(ref, pred)))

print("\n=== 3. LOUD SYNTHETIC STRESS TESTS (ACTIVE LIMITING + SAT + DE-ESSER + OS=1) ===")
# 16384 frames of loud multi-tone (200Hz + 3kHz + 10kHz, peak ~ 1.5!)
N_syn = 16384
loud = array.array("f", [0.0] * (N_syn * 2))
for i in range(N_syn):
    env = 0.05 if i < 2048 else (1.5 if i < 8192 else 0.3)
    vL = env * (0.5*math.sin(2*math.pi*211*i/48000) + 0.3*math.sin(2*math.pi*3117*i/48000) + 0.2*math.sin(2*math.pi*9973*i/48000))
    vR = env * (0.5*math.sin(2*math.pi*211*i/48000 + 0.7) + 0.3*math.sin(2*math.pi*3117*i/48000 - 0.5) + 0.2*math.sin(2*math.pi*9973*i/48000 + 1.1))
    loud[i*2] = vL; loud[i*2+1] = vR

for box in ["ControlFreakLF", "ControlFreakHF"]:
    ref = oracle.run_box(box, loud, 2, block_size=512)
    st = Stage09ControlFreak.from_introspect(box)
    pred = st.process_interleaved(loud, 2, block_size=512)
    print("  " + oracle.fmt_cmp(f"{box} LOUD multi-tone (peak=1.5)", oracle.compare_f32(ref, pred)))
