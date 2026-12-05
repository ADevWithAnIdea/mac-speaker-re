import array, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
for name in ["system_sounds_v100_Poff", "speech_v100_Poff", "stepped_pink_v100_Pdef"]:
    cap_dir = oracle.CAPTURES_DIR / name
    t3 = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
    cf = oracle.deinterleave(oracle.read_f32(cap_dir / "09_ControlFreak.f32"), 4)
    lf_in = oracle.interleave([t3[0], t3[1]])
    lf_ref = oracle.interleave([cf[0], cf[1]])
    # Exact LF sat_only (0 ULP proved!)
    lf_sat = Stage09ControlFreak.from_introspect("ControlFreakLF", enable_sat=True, enable_limiter=False).process_interleaved(lf_in, 2, 512)
    with open(f"{SCRATCH}/lf_sat_{name}.f32", "wb") as f: lf_sat.tofile(f)
    with open(f"{SCRATCH}/lf_ref_{name}.f32", "wb") as f: lf_ref.tofile(f)
    print(f"Saved {name}: {len(lf_sat)//2} frames")
