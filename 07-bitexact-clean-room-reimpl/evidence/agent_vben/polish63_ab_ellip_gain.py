import array
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages import stage02_virtbass as s02


def test_mode(gain_mode, perm):
    # Monkey-patch design_elliptic_ai_f32 to return requested gain_mode & perm
    orig = s02._orig_ell if hasattr(s02, "_orig_ell") else s02.design_elliptic_ai_f32
    s02._orig_ell = orig

    def custom_ell(order=7, rp_db=1.0, rs_db=100.0, fp_hz=2000.0, sr=48000.0):
        # orig returns [s3, s2, s1, s0]
        raw = orig(order, rp_db, rs_db, fp_hz, sr, gain_mode=gain_mode)
        # raw is [s3, s2, s1, s0] -> map index 0=s0, 1=s1, 2=s2, 3=s3
        by_s = {3: raw[0], 2: raw[1], 1: raw[2], 0: raw[3]}
        return [by_s[i] for i in perm]

    s02.design_elliptic_ai_f32 = custom_ell

    import json
    intro = json.loads(Path("/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json").read_text())
    vb_box = [b for b in intro["boxes"] if b["name"] == "VirtBass"][0]
    params = {int(p["id"]): p for p in vb_box["params"]}
    x_sys2 = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "01_Norm.f32")[:96000 * 2]
    res = {}
    for nm, ov in [
        ("Mon2", {1: 2.0}),
        ("DryF", {7: -100.0, 0: 0.0}),
        ("Mon3a0", {1: 3.0, 0: 0.0}),
        ("Mon3a1", {1: 3.0, 0: 1.0}),
        ("Mon1", {}),
    ]:
        oo = oracle.run_box("VirtBass", x_sys2, block_size=512, overrides=[("VirtBass", k, v) for k, v in ov.items()])
        vb = s02.Stage02VirtBass.from_virtbass_params(params, overrides=ov)
        pr = vb.process_interleaved(x_sys2, block_size=512)
        st = oracle.compare_f32(oo, pr)
        res[nm] = (st["snr_db"], st["max_abs"], st["diffs"])

    # Also test full system_sounds & step_transients
    for cap in ("system_sounds_v100_Poff", "step_transients_v100_Poff", "speech_v100_Poff", "bass_sines_v100_Poff"):
        xi = oracle.read_f32(oracle.CAPTURES_DIR / cap / "01_Norm.f32")
        xo = oracle.read_f32(oracle.CAPTURES_DIR / cap / "02_VirtBass.f32")
        vb = s02.Stage02VirtBass.from_virtbass_params(params)
        pr = vb.process_interleaved(xi, block_size=512)
        st = oracle.compare_f32(xo, pr)
        res[cap[:4]] = (st["snr_db"], st["max_abs"], st["diffs"])

    s_str = " | ".join(f"{k}:{v[0]:6.2f}" for k, v in res.items())
    print(f"  {gain_mode:9s} {perm}: {s_str}")


def main():
    for gm in ("all_on_s0", "unity_DC", "eq_g"):
        for perm in [(3, 2, 1, 0), (2, 3, 1, 0), (3, 1, 2, 0)]:
            test_mode(gm, perm)


if __name__ == "__main__":
    main()
