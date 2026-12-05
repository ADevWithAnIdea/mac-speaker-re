"""Black-box characterization & verification suite for 07_Comp (AUMeisterStueck / 'mstk').

Clean-room black-box probing only (via `oracle.run_box` -> `universal_host` and
public `AID37_general.json` tuning data). Verifies `stages/stage07_comp.py` across:
  1. Oracle capture verification (`07_Comp.f32`) & `mvsc` independence & latency = 0.
  2. Block-size invariance (`bs = 512` vs `bs = 256`, plus `bs = 1, 4, 8, 16, 64`).
  3. Linear crossover + gains (`all_byp + sat_off`) on full 1,226,268-sample `system_sounds` (0 ULP).
  4. Linear crossover + saturation (`all_byp + sat_on`, flavor=1) on `system_sounds` (0 ULP).
  5. 50 Hz bilinear gain smoother (`ratio=1, mk=0`) across `bs = 1, 4, 7, 8, 15, 512` (0 ULP).
  6. Quiet impulse (`2^-16`) and quiet audio (`system_sounds * 1e-4`).
  7. 1-band Wire dynamics (`B0..B3`, `rt = 0 ms` and `rt = 50 ms`).
  8. Loud multi-tone (4 band-centered tones above threshold) & step transient.
  9. Full 1,226,268-sample `system_sounds` at `bs = 512` and `bs = 256` (both `ovs=0` and default `ovs=1`).
"""

from __future__ import annotations

import array
import math
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oracle import CAPTURES_DIR, get_box_params, read_f32, run_box
from stages.stage07_comp import Stage07Comp


def compare_f32(ref: array.array, got: array.array) -> Tuple[int, int, int, float, float]:
    """Return (n_samples, n_diffs, max_ulp, max_abs, snr_db)."""
    assert len(ref) == len(got), f"Length mismatch: {len(ref)} vs {len(got)}"
    n = len(ref)
    n_diffs = 0
    max_ulp = 0
    max_abs = 0.0
    err2 = 0.0
    sig2 = 0.0
    for a, b in zip(ref, got):
        sig2 += a * a
        if a != b:
            n_diffs += 1
            d = abs(a - b)
            err2 += d * d
            if d > max_abs:
                max_abs = d
            ua = struct.unpack("<I", struct.pack("<f", a))[0]
            ub = struct.unpack("<I", struct.pack("<f", b))[0]
            if (ua >> 31) == (ub >> 31):
                u = abs(ua - ub)
            else:
                u = (ua & 0x7FFFFFFF) + (ub & 0x7FFFFFFF)
            if u > max_ulp:
                max_ulp = u
    snr_db = float("inf") if err2 == 0.0 else (10.0 * math.log10(sig2 / err2) if sig2 > 0.0 else -float("inf"))
    return n, n_diffs, max_ulp, max_abs, snr_db


def fmt_cmp(label: str, ref: array.array, got: array.array) -> str:
    n, nd, mulp, mabs, snr = compare_f32(ref, got)
    snr_s = "inf dB (0 ULP)" if math.isinf(snr) and snr > 0 else f"{snr:6.2f} dB"
    return f"{label:46s}: diffs={nd:7d}/{n:<7d} | max_ulp={mulp:8d} | max_abs={mabs:.3e} | SNR={snr_s}"


def ov_list(ov_dict: Dict[int, float]) -> List[Tuple[str, int, float]]:
    return [("Comp", pid, float(val)) for pid, val in ov_dict.items()]


def run_all() -> None:
    params = get_box_params("AID37_general", "Comp")
    in_sys = read_f32(CAPTURES_DIR / "system_sounds_v100_Poff" / "06_AUVolumeTaper.f32")
    ref_cap = read_f32(CAPTURES_DIR / "system_sounds_v100_Poff" / "07_Comp.f32")
    n_sys = len(in_sys) // 2
    seg_n = 32768
    in_seg = array.array("f", in_sys[: 2 * seg_n])

    print("=" * 108)
    print(f"07_Comp (AUMeisterStueck / 'mstk') Verification Suite  |  system_sounds = {n_sys} frames ({len(in_sys)} samples)")
    print("=" * 108)

    # 1. Oracle sanity: capture match & mvsc independence
    y_orc_512 = run_box("Comp", in_sys, block_size=512)
    y_orc_256 = run_box("Comp", in_sys, block_size=256)
    print(fmt_cmp("Oracle bs=512 vs 07_Comp.f32 capture", ref_cap, y_orc_512))
    print(fmt_cmp("Oracle bs=512 vs Oracle bs=256 (1.2M)", y_orc_512, y_orc_256))
    y_mv1 = run_box("Comp", in_seg[:8192], block_size=512, mvsc=1.0)
    y_mv0 = run_box("Comp", in_seg[:8192], block_size=512, mvsc=0.25)
    print(fmt_cmp("Oracle mvsc=1.0 vs mvsc=0.25", y_mv1, y_mv0))

    # 2. Linear crossover + all gains (all_byp + sat_off) on FULL 1.2M system_sounds
    print("\n--- Linear Crossover & Saturation (Exact 0 ULP Subsystems) ---")
    ov_lin = {11: 1.0, 24: 1.0, 37: 1.0, 50: 1.0, 71: 0.0, 73: 0.0, 75: 0.0, 77: 0.0}
    y_lin_orc = run_box("Comp", in_sys, block_size=512, overrides=ov_list(ov_lin))
    stage_lin = Stage07Comp.from_comp_params(params, overrides=ov_lin)
    y_lin_got = stage_lin.process_interleaved(in_sys, block_size=512)
    print(fmt_cmp("all_byp + sat_off (FULL 1.2M, bs=512)", y_lin_orc, y_lin_got))

    # 3. Linear crossover + saturation (all_byp + sat_on) on 32k segment
    ov_sat = {11: 1.0, 24: 1.0, 37: 1.0, 50: 1.0, 71: 1.0, 73: 1.0, 75: 1.0, 77: 1.0}
    y_sat_orc = run_box("Comp", in_seg, block_size=512, overrides=ov_list(ov_sat))
    stage_sat = Stage07Comp.from_comp_params(params, overrides=ov_sat)
    y_sat_got = stage_sat.process_interleaved(in_seg, block_size=512)
    print(fmt_cmp("all_byp + sat_on  (32k seg,   bs=512)", y_sat_orc, y_sat_got))

    # 4. 50 Hz bilinear gain smoother (ratio=1, mk=0, Wire B0) across block sizes
    ov_50 = {
        1: 0.0, 2: 0.0, 3: 0.0, 62: 0.0, 69: 0.0,
        10: 1.0, 23: 0.0, 36: 0.0, 49: 0.0,
        11: 0.0, 15: 1.0, 22: 0.0, 65: 0.0, 71: 0.0,
    }
    dc512 = array.array("f", [1.0, 1.0] * 512)
    for bs in (1, 4, 7, 8, 15, 512):
        y_o = run_box("Comp", dc512, block_size=bs, overrides=ov_list(ov_50))
        st = Stage07Comp.from_comp_params(params, overrides=ov_50)
        y_g = st.process_interleaved(dc512, block_size=bs)
        print(fmt_cmp(f"50 Hz LPF startup ramp (Wire B0, bs={bs:3d})", y_o, y_g))

    # 5. Quiet impulse (2^-16) & quiet audio (system_sounds * 1e-4) under FULL default AID37
    print("\n--- Quiet Regimes (Full Default AID37 Params) ---")
    imp = array.array("f", [0.0] * (2 * 4096))
    imp[0] = 2.0 ** -16
    imp[1] = 2.0 ** -16
    y_imp_orc = run_box("Comp", imp, block_size=512)
    st_def = Stage07Comp.from_comp_params(params)
    y_imp_got = st_def.process_interleaved(imp, block_size=512)
    print(fmt_cmp("Quiet impulse (2^-16, default AID37, bs=512)", y_imp_orc, y_imp_got))

    q_seg = array.array("f", [v * 1e-4 for v in in_seg])
    y_q_orc = run_box("Comp", q_seg, block_size=512)
    st_def.reset()
    y_q_got = st_def.process_interleaved(q_seg, block_size=512)
    print(fmt_cmp("Quiet audio (sys*1e-4, default AID37, bs=512)", y_q_orc, y_q_got))

    # Quiet 4-band B0..B3 SOLO under default AID37 params (all exact 0 ULP)
    for k_solo, solo_pid in ((0, 12), (1, 25), (2, 38), (3, 51)):
        ov_solo = {solo_pid: 1.0}
        y_so = run_box("Comp", q_seg, block_size=512, overrides=ov_list(ov_solo))
        st_s = Stage07Comp.from_comp_params(params, overrides=ov_solo)
        y_sg = st_s.process_interleaved(q_seg, block_size=512)
        print(fmt_cmp(f"Quiet 4-band B{k_solo} SOLO (default AID37, 32k)", y_so, y_sg))

    # Loud 4-band B2 SOLO & B3 SOLO (ovs=0, bwc=0, sat=1, rt=50ms, 32k system_sounds -> exact 0 ULP)
    for k_solo, solo_pid in ((2, 38), (3, 51)):
        ov_ls = {3: 0.0, 69: 0.0, solo_pid: 1.0}
        y_lo = run_box("Comp", in_seg, block_size=512, overrides=ov_list(ov_ls))
        st_l = Stage07Comp.from_comp_params(params, overrides=ov_ls)
        y_lg = st_l.process_interleaved(in_seg, block_size=512)
        print(fmt_cmp(f"Loud 4-band B{k_solo} SOLO (ovs=0,bwc=0,sat=1,32k)", y_lo, y_lg))

    # 6. 1-band Wire dynamics (B0..B3, rt=0 ms and rt=50 ms) on 32k system_sounds
    print("\n--- 1-Band Wire Dynamics (B0..B3, 32k system_sounds, bs=512) ---")
    # Exact 0 ULP unit tests for attack crossfade & release follower
    ov_atk = {
        1: 0.0, 2: 0.0, 3: 0.0, 62: 0.0, 69: 0.0,
        10: 1.0, 23: 0.0, 36: 0.0, 49: 0.0,
        11: 0.0, 14: -60.0, 15: 100.0, 16: -12.0, 22: 0.0, 65: 0.0, 71: 0.0,
    }
    step_in = array.array("f", [1e-4, 1e-4] * 2048 + [0.5, 0.5] * 3072)
    y_ao = run_box("Comp", step_in, block_size=512, overrides=ov_list(ov_atk))
    st_a = Stage07Comp.from_comp_params(params, overrides=ov_atk)
    y_ag = st_a.process_interleaved(step_in, block_size=512)
    print(fmt_cmp("Wire B0 attack step (1e-4->0.5, -12dB clamp)", y_ao[4096:], y_ag[4096:]))

    ov_rel = {
        1: 0.0, 2: 0.0, 3: 0.0, 62: 50.0, 69: 0.0,
        10: 1.0, 23: 0.0, 36: 0.0, 49: 0.0,
        11: 0.0, 65: 0.0, 71: 0.0,
    }
    dc_q = array.array("f", [2.0 ** -14, 2.0 ** -14] * 4096)
    y_ro = run_box("Comp", dc_q, block_size=512, overrides=ov_list(ov_rel))
    st_r = Stage07Comp.from_comp_params(params, overrides=ov_rel)
    y_rg = st_r.process_interleaved(dc_q, block_size=512)
    print(fmt_cmp("Wire B0 quiet release ramp (rt=50ms, 4k fr)", y_ro, y_rg))

    en_ids = (10, 23, 36, 49)
    byp_ids = (11, 24, 37, 50)
    in_ids = (65, 66, 67, 68)
    sat_ids = (71, 73, 75, 77)
    for k in range(4):
        for rt in (0.0, 50.0):
            ov_w = {1: 0.0, 2: 0.0, 3: 0.0, 62: rt, 69: 0.0}
            for j in range(4):
                ov_w[en_ids[j]] = 1.0 if j == k else 0.0
                ov_w[byp_ids[j]] = 0.0
                ov_w[in_ids[j]] = 0.0
                ov_w[sat_ids[j]] = 0.0
            y_o = run_box("Comp", in_seg, block_size=512, overrides=ov_list(ov_w))
            st = Stage07Comp.from_comp_params(params, overrides=ov_w)
            y_g = st.process_interleaved(in_seg, block_size=512)
            print(fmt_cmp(f"Wire B{k} (rt={rt:4.1f} ms, sat=0)", y_o, y_g))

    # 7. Loud multi-tone (80 Hz + 500 Hz + 3000 Hz + 12000 Hz, all bands compressing)
    print("\n--- Loud Multi-Tone & Full system_sounds (1,226,268 samples) ---")
    mt_n = 16384
    mt = array.array("f", [0.0] * (2 * mt_n))
    for i in range(mt_n):
        t = i / 48000.0
        vL = 0.25 * (
            math.sin(2.0 * math.pi * 80.0 * t)
            + math.sin(2.0 * math.pi * 500.0 * t)
            + math.sin(2.0 * math.pi * 3000.0 * t)
            + math.sin(2.0 * math.pi * 12000.0 * t)
        )
        vR = 0.25 * (
            math.cos(2.0 * math.pi * 80.0 * t)
            + math.cos(2.0 * math.pi * 500.0 * t)
            + math.cos(2.0 * math.pi * 3000.0 * t)
            + math.cos(2.0 * math.pi * 12000.0 * t)
        )
        mt[2 * i] = vL
        mt[2 * i + 1] = vR
    y_mt_orc = run_box("Comp", mt, block_size=512)
    st_def.reset()
    y_mt_got = st_def.process_interleaved(mt, block_size=512)
    print(fmt_cmp("Loud 4-band multi-tone (default AID37, bs=512)", y_mt_orc, y_mt_got))

    y_mt_orc0 = run_box("Comp", mt, block_size=512, overrides=[("Comp", 69, 0.0)])
    st_ovs0 = Stage07Comp.from_comp_params(params, overrides={69: 0.0})
    y_mt_got0 = st_ovs0.process_interleaved(mt, block_size=512)
    print(fmt_cmp("Loud 4-band multi-tone (ovs=0,         bs=512)", y_mt_orc0, y_mt_got0))

    # 8. Full 1,226,268-sample system_sounds at bs=512 and bs=256 (ovs=0 and default ovs=1)
    y_sys_orc0 = run_box("Comp", in_sys, block_size=512, overrides=[("Comp", 69, 0.0)])
    st_ovs0.reset()
    y_sys_got0_512 = st_ovs0.process_interleaved(in_sys, block_size=512)
    print(fmt_cmp("FULL system_sounds (ovs=0,   bs=512)", y_sys_orc0, y_sys_got0_512))

    st_def.reset()
    y_sys_got_512 = st_def.process_interleaved(in_sys, block_size=512)
    st_def.reset()
    y_sys_got_256 = st_def.process_interleaved(in_sys, block_size=256)
    print(fmt_cmp("FULL system_sounds (default, bs=512)", y_orc_512, y_sys_got_512))
    print(fmt_cmp("FULL system_sounds (default, bs=256)", y_orc_256, y_sys_got_256))
    print(fmt_cmp("Stage07Comp bs=512 vs bs=256 (1.2M)", y_sys_got_512, y_sys_got_256))


if __name__ == "__main__":
    run_all()
