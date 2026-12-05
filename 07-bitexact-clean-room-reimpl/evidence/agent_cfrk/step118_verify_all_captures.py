import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

cap_root = oracle.CAPTURES_DIR
for cap_dir in sorted(cap_root.iterdir()):
    if not cap_dir.is_dir():
        continue
    f_in = cap_dir / "08_Tone3.f32"
    f_ref = cap_dir / "09_ControlFreak.f32"
    if not f_in.exists() or not f_ref.exists():
        continue
    chs_in = oracle.deinterleave(oracle.read_f32(f_in), 4)
    chs_ref = oracle.deinterleave(oracle.read_f32(f_ref), 4)
    lf_in = oracle.interleave([chs_in[0], chs_in[1]])
    hf_in = oracle.interleave([chs_in[2], chs_in[3]])
    lf_ref = oracle.interleave([chs_ref[0], chs_ref[1]])
    hf_ref = oracle.interleave([chs_ref[2], chs_ref[3]])

    lf_pred = Stage09ControlFreak.from_introspect("ControlFreakLF").process_interleaved(lf_in, 2, 512)
    hf_pred = Stage09ControlFreak.from_introspect("ControlFreakHF").process_interleaved(hf_in, 2, 512)
    print(f"=== {cap_dir.name} ({len(chs_in[0])} frames) ===")
    print("  " + oracle.fmt_cmp("LF", oracle.compare_f32(lf_ref, lf_pred)))
    print("  " + oracle.fmt_cmp("HF", oracle.compare_f32(hf_ref, hf_pred)))
