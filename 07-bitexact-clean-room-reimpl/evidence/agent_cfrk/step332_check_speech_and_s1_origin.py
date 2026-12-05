import array, ctypes, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
# Save speech LF input and oracle LF sat_only ref to scratch for fast C testing
cap_dir = oracle.CAPTURES_DIR / "speech_v100_Poff"
t3 = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
lf_in = oracle.interleave([t3[0], t3[1]])
ov_sat = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1)]
ref_sat = oracle.run_box("ControlFreakLF", lf_in, 2, block_size=512, overrides=ov_sat)
with open(f"{SCRATCH}/speech_lf_in.f32", "wb") as f: lf_in.tofile(f)
with open(f"{SCRATCH}/speech_lf_sat_ref.f32", "wb") as f: ref_sat.tofile(f)
print(f"Saved speech LF sat_only: {len(lf_in)//2} frames")
