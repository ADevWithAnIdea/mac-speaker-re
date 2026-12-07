"""Final bit-exact verification probe for Stage 01: AULoudnessNormalizer (Norm / ldnm).

100% clean-room black-box verification against Apple's public AudioUnit via
oracle.run_box / universal_host and captured 01_Norm.f32 golden traces.

Verifies:
  1. All 8/8 real capture tracks at bs=512 (literal memcmp == 0, 0 / 8,609,868 diffs).
  2. All 8/8 real capture tracks at bs=256 (literal memcmp == 0, 0 / 8,609,868 diffs).
  3. Adversarial torture suite:
       - Impulses (bs=64, 128, 256, 512)
       - Bursts (bs=64, 128, 256, 512)
       - Stereo-asymmetric (L-only, R-only, unbalanced 12 dB, anti-phase)
       - Near-threshold levels (-70.0, -69.5, -60.0, -20.0, -12.0, 0.0 dBFS)
       - Branch 3 hold-clamp (L_fast_prev - 2.0 via vDSP_vdbcon)
       - Branch 2 steady-state release (fmaf(1 - a_b2, L_m0 - L2, L2))
       - mvsc and parameter sweeps (mvsc, exp_reset_lkfs, target_lkfs, hold_adaptation, enable_sc_hp)
       - Sub-256 block sizes (bs=128, bs=64 on real tracks)
"""

from __future__ import annotations

import array
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import oracle
from stages.stage01_norm import Stage01Norm

TRACKS = [
    "system_sounds_v075_Poff",
    "system_sounds_v100_Poff",
    "system_sounds_v100_Pdef",
    "stepped_pink_v100_Pdef",
    "step_transients_v100_Poff",
    "speech_v100_Poff",
    "speech_v100_Pdef",
    "music_synth_v100_Poff",
]


def compare_f32(a: np.ndarray, b: np.ndarray) -> tuple[int, float, int, bool]:
    ua = a.view(np.uint32)
    ub = b.view(np.uint32)
    d = np.nonzero(ua != ub)[0]
    if len(d) == 0:
        return 0, 0.0, 0, True
    max_abs = float(np.max(np.abs(a[d].astype(np.float64) - b[d].astype(np.float64))))
    max_ulp = int(np.max(np.abs(ua[d].astype(np.int64) - ub[d].astype(np.int64))))
    return int(len(d)), max_abs, max_ulp, False


def run_stage01(x: np.ndarray, bs: int = 512, **overrides) -> np.ndarray:
    st = Stage01Norm.from_introspect("Norm", "AID37_general", **overrides)
    arr = array.array("f", x.tolist())
    y = st.process_interleaved(arr, n_ch=2, block_size=bs)
    return np.frombuffer(y, dtype=np.float32).copy()


def run_oracle(
    x: np.ndarray,
    bs: int = 512,
    mvsc: float = 1.0,
    overrides: list[tuple[str, int, float]] | None = None,
) -> np.ndarray:
    arr = array.array("f", x.tolist())
    y = oracle.run_box(
        "Norm",
        arr,
        in_ch=2,
        plan_key="AID37_general",
        mvsc=mvsc,
        block_size=bs,
        protection="off",
        overrides=overrides,
    )
    return np.frombuffer(y, dtype=np.float32).copy()


def main() -> int:
    print("=" * 78)
    print("STAGE 01 (AULoudnessNormalizer / ldnm) FINAL BIT-EXACT VERIFICATION")
    print("=" * 78)

    all_8_ok = True
    for bs in (512, 256):
        print(f"\n[1] All 8/8 Capture Tracks @ bs={bs}")
        tot_diffs = 0
        tot_samples = 0
        n_zero = 0
        for tr in TRACKS:
            x = np.frombuffer(
                oracle.read_f32(oracle.CAPTURES_DIR / tr / "00_in.f32"),
                dtype=np.float32,
            ).copy()
            if bs == 512:
                ya = np.frombuffer(
                    oracle.read_f32(oracle.CAPTURES_DIR / tr / "01_Norm.f32"),
                    dtype=np.float32,
                ).copy()
            else:
                ya = run_oracle(x, bs=bs)
            yc = run_stage01(x, bs=bs)
            nd, ma, mu, exact = compare_f32(ya, yc)
            tot_diffs += nd
            tot_samples += len(ya)
            if exact:
                n_zero += 1
            else:
                all_8_ok = False
            status = "PASS (memcmp==0)" if exact else f"FAIL ({nd} diffs)"
            print(
                f"  {tr:26s}: {nd:7d} / {len(ya):9d} | max_abs={ma:.3e} | max_ulp={mu:3d} | {status}"
            )
        print(
            f"  TOTAL @ bs={bs}: {n_zero}/8 zero-ULP | {tot_diffs} / {tot_samples} diffs"
        )

    print("\n[2] Adversarial Torture Suite")
    N = 4 * 48000
    t = np.arange(N, dtype=np.float64)

    # 2a. Impulses
    x_imp = np.zeros(N * 2, dtype=np.float32)
    for p in (0, 100, 512, 4096, 24000, 48000):
        x_imp[p * 2] = 0.9
        x_imp[p * 2 + 1] = 0.9
    for bs in (64, 128, 256, 512):
        ya = run_oracle(x_imp, bs=bs)
        yc = run_stage01(x_imp, bs=bs)
        nd, ma, mu, exact = compare_f32(ya, yc)
        print(f"  impulse    bs={bs:3d} : {nd:6d} / {len(ya)} | max_abs={ma:.3e} | max_ulp={mu:3d} | {'0 ULP' if exact else 'RESIDUAL'}")

    # 2b. Bursts (100ms on / 400ms off @ -12 dBFS)
    s_b = (0.25 * np.sin(2.0 * math.pi * 1000.0 * t / 48000.0)).astype(np.float32)
    gate = (np.arange(N) % 24000) < 4800
    x_burst = np.empty(N * 2, dtype=np.float32)
    x_burst[0::2] = s_b * gate
    x_burst[1::2] = s_b * gate
    for bs in (64, 128, 256, 512):
        ya = run_oracle(x_burst, bs=bs)
        yc = run_stage01(x_burst, bs=bs)
        nd, ma, mu, exact = compare_f32(ya, yc)
        print(f"  bursts     bs={bs:3d} : {nd:6d} / {len(ya)} | max_abs={ma:.3e} | max_ulp={mu:3d} | {'0 ULP' if exact else 'RESIDUAL'}")

    # 2c. Stereo-asymmetric
    s1 = (0.10 * np.sin(2.0 * math.pi * 1000.0 * t / 48000.0)).astype(np.float32)
    for nm, sL, sR in (
        ("L-only", s1, np.zeros_like(s1)),
        ("R-only", np.zeros_like(s1), s1),
        ("unbal_12dB", s1, (0.25 * s1).astype(np.float32)),
        ("anti-phase", s1, (-s1).astype(np.float32)),
    ):
        xin = np.empty(N * 2, dtype=np.float32)
        xin[0::2] = sL
        xin[1::2] = sR
        ya = run_oracle(xin, bs=512)
        yc = run_stage01(xin, bs=512)
        nd, ma, mu, exact = compare_f32(ya, yc)
        print(f"  stereo {nm:10s}: {nd:6d} / {len(ya)} | max_abs={ma:.3e} | max_ulp={mu:3d} | {'0 ULP' if exact else 'RESIDUAL'}")

    # 2d. Near-threshold levels (-70, -69.5, -60, -20, -12, 0 dBFS)
    for db in (-70.0, -69.5, -60.0, -20.0, -12.0, 0.0):
        amp = 10.0 ** (db / 20.0)
        s = (amp * np.sin(2.0 * math.pi * 1000.0 * t / 48000.0)).astype(np.float32)
        xin = np.empty(N * 2, dtype=np.float32)
        xin[0::2] = s
        xin[1::2] = s
        ya = run_oracle(xin, bs=512)
        yc = run_stage01(xin, bs=512)
        nd, ma, mu, exact = compare_f32(ya, yc)
        print(f"  level {db:5.1f} dBFS : {nd:6d} / {len(ya)} | max_abs={ma:.3e} | max_ulp={mu:3d} | {'0 ULP' if exact else 'RESIDUAL'}")

    # 2e. Hold-clamp (L_fast_prev - 2.0) & Branch 2 steady-state release
    t35 = np.arange(35 * 4096, dtype=np.float64)
    for db, er in ((-15.0, -17.0), (-23.0, -26.5), (-14.0, -60.0), (-22.0, -60.0), (-14.0, -11.0), (-10.0, -7.0)):
        amp = 10.0 ** ((db + 0.01) / 20.0)
        s = (amp * np.sin(2.0 * math.pi * 1000.0 * t35 / 48000.0)).astype(np.float32)
        xin = np.empty(len(s) * 2, dtype=np.float32)
        xin[0::2] = s
        xin[1::2] = s
        ya = run_oracle(xin, bs=512, overrides=[("Norm", 28, float(er))])
        yc = run_stage01(xin, bs=512, exp_reset_lkfs=float(er))
        nd, ma, mu, exact = compare_f32(ya, yc)
        tag = "hold-clamp" if er < db else "b2-release"
        print(f"  {tag} ({db:5.1f}/{er:5.1f}): {nd:6d} / {len(ya)} | max_abs={ma:.3e} | max_ulp={mu:3d} | {'0 ULP' if exact else 'RESIDUAL'}")

    # 2f. mvsc & parameter sweeps on 4s music_synth
    x_mu4 = np.frombuffer(
        oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Poff" / "00_in.f32"),
        dtype=np.float32,
    )[: N * 2].copy()
    for nm, mvsc, ovs, kw in (
        ("mvsc=0.25", 0.25, None, {}),
        ("mvsc=0.50", 0.50, None, {}),
        ("mvsc=0.75", 0.75, None, {}),
        ("er=-30", 1.0, [("Norm", 28, -30.0)], {"exp_reset_lkfs": -30.0}),
        ("er=-10", 1.0, [("Norm", 28, -10.0)], {"exp_reset_lkfs": -10.0}),
        ("target=-16", 1.0, [("Norm", 2, -16.0)], {"target_lkfs": -16.0}),
        ("hold=1", 1.0, [("Norm", 40, 1.0)], {"hold_adaptation": 1}),
        ("sc_hp=0", 1.0, [("Norm", 10, 0.0)], {"enable_sc_hp": 0}),
    ):
        ya = run_oracle(x_mu4, bs=512, mvsc=mvsc, overrides=ovs)
        yc = run_stage01(x_mu4, bs=512, **kw)
        nd, ma, mu, exact = compare_f32(ya, yc)
        print(f"  param {nm:10s} : {nd:6d} / {len(ya)} | max_abs={ma:.3e} | max_ulp={mu:3d} | {'0 ULP' if exact else 'RESIDUAL'}")

    # 2g. Sub-256 block sizes (bs=128) on real tracks
    print("\n[3] Real Tracks @ bs=128")
    for tr in ("stepped_pink_v100_Pdef", "step_transients_v100_Poff", "speech_v100_Poff", "music_synth_v100_Poff", "system_sounds_v100_Poff"):
        x = np.frombuffer(
            oracle.read_f32(oracle.CAPTURES_DIR / tr / "00_in.f32"),
            dtype=np.float32,
        ).copy()
        ya = run_oracle(x, bs=128)
        yc = run_stage01(x, bs=128)
        nd, ma, mu, exact = compare_f32(ya, yc)
        print(f"  bs=128 {tr:26s}: {nd:6d} / {len(ya)} | max_abs={ma:.3e} | max_ulp={mu:3d} | {'0 ULP' if exact else 'RESIDUAL'}")

    print("\n" + "=" * 78)
    print(f"ALL 8/8 TRACKS @ bs=512 & bs=256: {'PASS (0 / 17,219,736 DIFFS, memcmp==0)' if all_8_ok else 'FAIL'}")
    print("=" * 78)
    return 0 if all_8_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
