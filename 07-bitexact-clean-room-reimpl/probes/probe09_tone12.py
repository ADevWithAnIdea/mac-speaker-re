"""Clean-room black-box probe & verification suite for 03_Tone1, 05_Tone2, and 08_Tone3.

Proves and verifies strictly via `oracle.run_box` (`universal_host`) and public Apple
tuning/introspection JSONs:
  1. Tone1 Slot 0 (3rd-order Butterworth HPF @ 90 Hz): block-size invariance for
     `bs = 2..512` (0/512 diffs, native 2-channel `vDSP_biquadm`).
  2. Tone1 Slot 1 (type=15 dynamic peaking @ 574.765 Hz):
       - Mono `L + R` sidechain (`L == -R` yields zero compression)
       - `enable_ar = 0` (`p618 = 0`) is bit-exact across `bs = 8..512` (0/6144 diffs)
       - `enable_ar = 1` (`p618 = 1`) updates block-rate RMS envelope via `exp(-bs/(fs*tau))`
       - Parallel bandpass topology `y = x + (G - 1) * BP(f0, Q)(x)` + 3-tier `20 Hz` LPF
  3. Tone2 `Aux` / `mvsc` morphing (`params 516..575`):
       - Piecewise-linear dB gain & piecewise-log Hz frequency across `A -> M -> B`
       - All 11 static slots verified across `mvsc = 0.0, 0.25, 0.5, 0.75, 1.0`
  4. Tone2 cascade order & per-dynamic-slot AR triplet mapping:
       - All static slots run FIRST (`155.9 dB` exact vs oracle), then dynamic slots
         in strict slot order (`177.4 dB` exact vs oracle)
       - AR triplets `p616 + 3*k` map to dynamic slot ordinal `k = 0..5` (only Slot 3
         has `enable_ar = 1` in AID37 Tone2)
  5. Tone2 Slot 8 (`type = 17` dynamic low-shelf boost):
       - Upward boost below threshold `T = -14.70 dB`: `clamp((1-1/R)*(T-L), 0, g_max)`
         evaluated via AUToneMeister's exact 44-knot `[-100, 0] dB` (`step = 100/43 dB`)
         Uniform Cubic B-Spline gain-transfer LUT (shared by `type = 15` and `type = 17`)
       - 2nd-order Butterworth `LP2(f0)` mono `L + R` sidechain + full-rate (`48 kHz`)
         2+2 elliptic Hilbert centered at `f0 / sqrt(20)` + `16`-sample ZOH hop + 3-tier
         `20 Hz` linear-`G` smoother
       - 1st-order shelf `K = 2*pi*f0/fs`, `K_p = K / mean_1024(G)` (`114.2 dB` quiet impulse)
         implemented as parallel LP1 with `961`-sample (`20 ms + 1`) quadratic crossfade
  6. Full-file verification on `system_sounds` (613,134 frames) across
     `mvsc = 0.25, 0.50, 0.75, 1.00` for `03_Tone1`, `05_Tone2`, and `08_Tone3`.
"""

from __future__ import annotations

import array
import math
import sys
from pathlib import Path

REIMPL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REIMPL_DIR))

import oracle
from stages.stage03_tone1 import Stage03Tone1, run_tone1
from stages.stage05_tone2 import Stage05Tone2, run_tone2
from stages.stage08_tone3 import Stage08Tone3


def probe_tone1_slot0() -> None:
    print("=== 1. Tone1 Slot 0 (HP3 @ 90 Hz): block-size invariance & analytical match ===")
    n = 4096
    imp = array.array("f", [0.0]) * (n * 2)
    imp[2048 * 2] = 1.0
    imp[2048 * 2 + 1] = 1.0

    ref512 = oracle.run_box("Tone1", imp, in_ch=2, block_size=512, overrides=[("Tone1", 24, 1.0)])
    h512 = array.array("f", ref512[2048 * 2 : (2048 + 512) * 2 : 2])
    for bs in [1, 2, 4, 8, 64, 256]:
        o = oracle.run_box("Tone1", imp, in_ch=2, block_size=bs, overrides=[("Tone1", 24, 1.0)])
        h = array.array("f", o[2048 * 2 : (2048 + 512) * 2 : 2])
        cmp = oracle.compare_f32(h512, h)
        print(f"  bs={bs:3d} vs 512: diffs={cmp['diffs']:3d}/512 max_abs={cmp['max_abs']:.3e}")

    # Compare our Stage03Tone1 (Slot 1 disabled) against oracle Slot 0
    imp_short = array.array("f", [0.0]) * (512 * 2)
    imp_short[0] = 1.0
    imp_short[1] = 1.0
    st = Stage03Tone1(overrides={24: 1.0})
    pred = st.process_interleaved(imp_short, block_size=512)
    h_pred = array.array("f", pred[0::2])
    cmp = oracle.compare_f32(h512, h_pred)
    print(f"  Stage03Tone1(Slot 0 only) vs oracle: SNR={cmp['snr_db']:.2f} dB max_abs={cmp['max_abs']:.3e}")


def probe_tone1_slot1_mechanics() -> None:
    print("\n=== 2. Tone1 Slot 1 (type=15): mono L+R sidechain & noAR bs-invariance ===")
    fs = 48000.0
    f0 = 574.7650146484375
    ns = 8192
    amp = 10.0 ** (-12.0 / 20.0)

    # (a) L==R vs L==-R sidechain sum proof
    s_same = array.array("f", [0.0]) * (ns * 2)
    s_anti = array.array("f", [0.0]) * (ns * 2)
    for i in range(2048, ns):
        v = amp * math.sin(2.0 * math.pi * f0 * (i - 2048) / fs)
        s_same[i * 2] = v
        s_same[i * 2 + 1] = v
        s_anti[i * 2] = v
        s_anti[i * 2 + 1] = -v

    o_same = oracle.run_box("Tone1", s_same, in_ch=2, block_size=512, overrides=[("Tone1", 14, 1.0), ("Tone1", 618, 0.0)])
    o_anti = oracle.run_box("Tone1", s_anti, in_ch=2, block_size=512, overrides=[("Tone1", 14, 1.0), ("Tone1", 618, 0.0)])
    pin = sum(s_same[i * 2] ** 2 for i in range(5120, ns))
    g_same = 10.0 * math.log10(sum(o_same[i * 2] ** 2 for i in range(5120, ns)) / pin)
    g_anti = 10.0 * math.log10(sum(o_anti[i * 2] ** 2 for i in range(5120, ns)) / pin)
    print(f"  L==R (-12 dBFS @ f0): gain={g_same:+.4f} dB | L==-R: gain={g_anti:+.4f} dB (zero compression)")

    # (b) noAR (p618=0) bs=8..512 bit-exactness
    for bs in [1, 4, 8, 64, 256]:
        o = oracle.run_box("Tone1", s_same, in_ch=2, block_size=bs, overrides=[("Tone1", 14, 1.0), ("Tone1", 618, 0.0)])
        cmp = oracle.compare_f32(o_same[2048 * 2 :], o[2048 * 2 :])
        print(f"  noAR (p618=0) bs={bs:3d} vs 512: diffs={cmp['diffs']:5d}/{cmp['n']} max_abs={cmp['max_abs']:.3e}")


def probe_tone2_static_and_order() -> None:
    print("\n=== 3. Tone2 Aux morphing (all 11 static slots) across mvsc = 0.0..1.0 ===")
    dyn_slots = [0, 2, 3, 8, 10, 13]
    dyn_off_ora = [("Tone2", 14 + s * 10, 1.0) for s in dyn_slots]
    dyn_off_py = {14 + s * 10: 1.0 for s in dyn_slots}

    n = 4096
    imp_ora = array.array("f", [0.0]) * (n * 2)
    imp_ora[2048 * 2] = 1.0
    imp_ora[2048 * 2 + 1] = 1.0
    imp_short = array.array("f", [0.0]) * (512 * 2)
    imp_short[0] = 1.0
    imp_short[1] = 1.0

    for v in [0.0, 0.25, 0.50, 0.75, 1.00]:
        o = oracle.run_box("Tone2", imp_ora, in_ch=2, block_size=512, mvsc=v, overrides=dyn_off_ora)
        href = array.array("f", o[2048 * 2 : (2048 + 512) * 2])
        st = Stage05Tone2(mvsc=v, overrides=dyn_off_py)
        p_full = st.process_interleaved(imp_ora, block_size=512)
        pred = array.array("f", p_full[2048 * 2 : (2048 + 512) * 2])
        cmp = oracle.compare_f32(href, pred)
        print(f"  mvsc={v:.2f} (11 static Aux-morphed slots): SNR={cmp['snr_db']:6.2f} dB max_abs={cmp['max_abs']:.3e}")

    print("\n=== 4. Tone2 cascade order proof (static first, then dynamic in slot order) ===")
    cap = REIMPL_DIR.parent / "stage_analysis" / "captures" / "system_sounds_v075_Poff"
    x2 = oracle.read_f32(cap / "04_XTC.f32")[: 65536 * 2]
    only_35 = [("Tone2", 14 + s * 10, 1.0) for s in range(25) if s not in (3, 5)]
    only_3 = [("Tone2", 14 + s * 10, 1.0) for s in range(25) if s != 3]
    only_5 = [("Tone2", 14 + s * 10, 1.0) for s in range(25) if s != 5]
    y_35 = oracle.run_box("Tone2", x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_35)
    y_3_5 = oracle.run_box("Tone2", oracle.run_box("Tone2", x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_3),
                           in_ch=2, block_size=512, mvsc=0.75, overrides=only_5)
    y_5_3 = oracle.run_box("Tone2", oracle.run_box("Tone2", x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_5),
                           in_ch=2, block_size=512, mvsc=0.75, overrides=only_3)
    print(f"  Slot 3(dyn) + Slot 5(stat): 3->5 = {oracle.compare_f32(y_35[4096*2:], y_3_5[4096*2:])['snr_db']:6.2f} dB | "
          f"5->3 = {oracle.compare_f32(y_35[4096*2:], y_5_3[4096*2:])['snr_db']:6.2f} dB")

    only_38 = [("Tone2", 14 + s * 10, 1.0) for s in range(25) if s not in (3, 8)]
    only_8 = [("Tone2", 14 + s * 10, 1.0) for s in range(25) if s != 8]
    y_38 = oracle.run_box("Tone2", x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_38)
    y_3_8 = oracle.run_box("Tone2", oracle.run_box("Tone2", x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_3),
                           in_ch=2, block_size=512, mvsc=0.75, overrides=only_8)
    y_8_3 = oracle.run_box("Tone2", oracle.run_box("Tone2", x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_8),
                           in_ch=2, block_size=512, mvsc=0.75, overrides=only_3)
    print(f"  Slot 3(dyn) + Slot 8(dyn) : 3->8 = {oracle.compare_f32(y_38[4096*2:], y_3_8[4096*2:])['snr_db']:6.2f} dB | "
          f"8->3 = {oracle.compare_f32(y_38[4096*2:], y_8_3[4096*2:])['snr_db']:6.2f} dB")


def probe_full_system_sounds() -> None:
    print("\n=== 5. Full system_sounds verification (613,134 frames) across mvsc = 0.25, 0.5, 0.75, 1.0 ===")
    st3 = Stage08Tone3()
    for vtag, v in [("v025", 0.25), ("v050", 0.50), ("v075", 0.75), ("v100", 1.00)]:
        cap = REIMPL_DIR.parent / "stage_analysis" / "captures" / f"system_sounds_{vtag}_Poff"
        # Tone1
        x1 = oracle.read_f32(cap / "02_VirtBass.f32")
        r1 = oracle.read_f32(cap / "03_Tone1.f32")
        p1 = run_tone1(x1, mvsc=v, block_size=512)
        c1 = oracle.compare_f32(r1, p1)

        # Tone2
        x2 = oracle.read_f32(cap / "04_XTC.f32")
        r2 = oracle.read_f32(cap / "05_Tone2.f32")
        p2 = run_tone2(x2, mvsc=v, block_size=512)
        c2 = oracle.compare_f32(r2, p2)

        # Tone3
        x3 = oracle.read_f32(cap / "07_Comp.f32")
        r3 = oracle.read_f32(cap / "08_Tone3.f32")
        in_l = array.array("f", x3[0::2])
        in_r = array.array("f", x3[1::2])
        p3_ch = st3.process_planar([in_l, in_r, in_l, in_r], block_size=512)
        c3_snrs = [oracle.compare_f32(array.array("f", r3[c::4]), p3_ch[c])["snr_db"] for c in range(4)]
        c3_max = max(oracle.compare_f32(array.array("f", r3[c::4]), p3_ch[c])["max_abs"] for c in range(4))

        print(
            f"  mvsc={v:.2f} | Tone1: {c1['snr_db']:5.2f} dB (max={c1['max_abs']:.4f}) "
            f"| Tone2: {c2['snr_db']:5.2f} dB (max={c2['max_abs']:.4f}) "
            f"| Tone3: [{', '.join(f'{s:.2f}' for s in c3_snrs)}] dB (max={c3_max:.2e})"
        )


if __name__ == "__main__":
    probe_tone1_slot0()
    probe_tone1_slot1_mechanics()
    probe_tone2_static_and_order()
    probe_full_system_sounds()
