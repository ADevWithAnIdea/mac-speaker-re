import array, ctypes, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
box = "ControlFreakHF"
ov = [(box, 1, 0), (box, 14, 0), (box, 16, 1), (box, 10, 1), (box, 19, 12.0)]

# Save HF inputs and oracle refs (os=0, de=12, sat_only) for music_synth, speech, step_transients, stepped_pink
tracks = ["music_synth_v100_Poff", "speech_v100_Poff", "step_transients_v100_Poff", "stepped_pink_v100_Pdef"]
for name in tracks:
    cap_dir = oracle.CAPTURES_DIR / name
    t3 = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
    hf_in = oracle.interleave([t3[2], t3[3]])
    ref = oracle.run_box(box, hf_in, 2, block_size=512, overrides=ov)
    with open(f"{SCRATCH}/hf_in_{name}.f32", "wb") as f: hf_in.tofile(f)
    with open(f"{SCRATCH}/hf_ref0_de12_{name}.f32", "wb") as f: ref.tofile(f)
    print(f"Saved {name}: {len(hf_in)//2} frames")
