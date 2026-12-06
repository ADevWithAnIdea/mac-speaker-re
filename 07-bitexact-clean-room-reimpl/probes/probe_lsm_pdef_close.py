"""Black-box ablation & precision closing probes for Stage 10b LSM (Pdef)."""

from __future__ import annotations

import array
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef


def zero_tweeters(buf4: array.array) -> array.array:
    out = array.array("f", buf4)
    out[2::4] = array.array("f", [0.0]) * (len(buf4) // 4)
    out[3::4] = array.array("f", [0.0]) * (len(buf4) // 4)
    return out


def eval_case(label: str, x: array.array, params: dict, overrides=None, ref_override=None):
    if ref_override is not None:
        ref = ref_override
    else:
        ref = oracle.run_box(
            "LSM", x, in_ch=4, mvsc=1.0, block_size=512,
            protection="default", pilot="off", overrides=overrides,
        )
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=overrides)
    pred = st.process_interleaved(x, in_ch=4, block_size=512)
    res_all = oracle.compare_f32(ref, pred)
    ch_strs = []
    for ch in range(4):
        rc = oracle.compare_f32(array.array("f", ref[ch::4]), array.array("f", pred[ch::4]))
        if rc["exact"]:
            ch_strs.append(f"ch{ch}=0ULP")
        else:
            ch_strs.append(f"ch{ch}={rc['snr_db']:.2f}dB(max={rc['max_abs']:.2e})")
    print(f"  {label:38s}: ALL={res_all['snr_db']:6.2f}dB max={res_all['max_abs']:.2e} | " + ", ".join(ch_strs))
    return ref, pred, res_all


def run_ablation():
    params = oracle.get_box_params("AID37_general", "LSM")
    tracks = [
        "system_sounds_v100_Pdef",
        "speech_v100_Pdef",
        "music_synth_v100_Pdef",
        "sweep_m6_v100_Pdef",
    ]

    ov_vel_pk = [
        ("LSM", 1048580, 1.0),  # ControlSamplePeak
        ("LSM", 1048581, 0.0),  # ControlDisplacement
        ("LSM", 1048582, 1.0),  # ControlVelocity
        ("LSM", 1048583, 0.0),  # ControlPower
        ("LSM", 1048584, 0.0),  # ControlTemperature
    ]
    ov_vel_only = [
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
    ]
    ov_pk_only = [
        ("LSM", 1048580, 1.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 0.0),
    ]
    ov_temp_only = [
        ("LSM", 1048580, 0.0),
        ("LSM", 1048581, 0.0),
        ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0),
        ("LSM", 1048584, 1.0),
    ]

    for cap in tracks:
        print(f"\n==================== {cap} ====================")
        cap_dir = oracle.CAPTURES_DIR / cap
        x = oracle.read_f32(cap_dir / "09_ControlFreak.f32")
        x_notw = zero_tweeters(x)
        ref_cap = oracle.read_f32(cap_dir / "10_LSM.f32")

        # Case A: Mechanical only (zero tweeter input -> no masking!)
        eval_case("A0: VelOnly (zero tweeters)", x_notw, params, overrides=ov_vel_only)
        eval_case("A1: PeakOnly (zero tweeters)", x_notw, params, overrides=ov_pk_only)
        eval_case("A : Vel+Peak (zero tweeters)", x_notw, params, overrides=ov_vel_pk)

        # Case B: Mechanical + Masking (real tweeter input, Temp=0)
        ref_b, _, _ = eval_case("B : Vel+Peak + Masking (Temp=0)", x, params, overrides=ov_vel_pk)

        # Case C: Thermal only & Thermal delta in oracle
        eval_case("C0: TempOnly (real input)", x, params, overrides=ov_temp_only)
        ref_full, _, _ = eval_case("D : Full Pdef (live oracle)", x, params, overrides=None)

        # Oracle Thermal impact: compare Oracle(B) vs Oracle(Full)
        r_th_or = oracle.compare_f32(ref_b, ref_full)
        print(f"  --> Oracle Temp=0 vs Temp=1 delta     : diffs={r_th_or['diffs']}/{r_th_or['n']}, max_abs={r_th_or['max_abs']:.2e}, SNR={r_th_or['snr_db']:.2f}dB")

        # Oracle Masking impact: compare Oracle(A) ch0/ch1 vs Oracle(B) ch0/ch1
        ref_a = oracle.run_box("LSM", x_notw, in_ch=4, mvsc=1.0, block_size=512,
                               protection="default", pilot="off", overrides=ov_vel_pk)
        for ch in (0, 1):
            rm = oracle.compare_f32(array.array("f", ref_a[ch::4]), array.array("f", ref_b[ch::4]))
            print(f"  --> Oracle Masking delta ch{ch}          : diffs={rm['diffs']}/{rm['n']}, max_abs={rm['max_abs']:.2e}, SNR={rm['snr_db']:.2f}dB")

        # Check live oracle vs captured 10_LSM.f32
        r_cap = oracle.compare_f32(ref_cap, ref_full)
        print(f"  --> Capture vs Live Oracle            : diffs={r_cap['diffs']}/{r_cap['n']}, max_abs={r_cap['max_abs']:.2e}")


if __name__ == "__main__":
    run_ablation()
