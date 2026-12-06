"""Clean-room native macOS reimplementation of 08_Tone3 (AUToneMeister / tmst).

Clean-room provenance (see probes/probe04_tone3.py):
  - Runtime DSP engine: Apple's native 4-channel Accelerate `vDSP_biquadm`
    (`vDSP_biquadm_CreateSetup(..., numSections, 4)` + `vDSP_biquadm`),
    proven byte-exact (`0/512 diffs`, `0 ULP`) across all 21 sections of ch2
    (when Slot 7 is isolated) and across block sizes `bs=1` vs `bs=2..512`.
  - Strict slot-index cascade order `0..59` (active `state == 3` slots only;
    `state == 1` slots are bypassed).
  - Global `PhaseFlipChannels` bitmask negates selected output channels
    (in AID37 `PhaseFlipChannels = 3`, negating ch0 & ch1).
  - Parameter changes / startup trigger a 1920-sample (40 ms) quadratic
    crossfade `w(t) = (t / 1920)^2` between old and new filter banks;
    after frame 1920, steady-state output is 100% shift-invariant (`0 diffs`).
  - Analytical closed-form coefficient design for all 6 filter types in AID37:
      * type 9 (Pure Gain): `[f32(10^(g/20)), 0, 0, 0, 0]` in-order (0 ULP exact)
      * type 4 (Butterworth HPF): Proakis/Mitra FMA poles + Nyquist norm
        `b0 = ((1 - a1) + a2) / 4` (0 ULP exact on Tone3 Slot 5 HP4 & Tone1 Slot 0 HP3)
      * type 3 (Butterworth LPF): Proakis/Mitra FMA poles + DC norm
        `b0 = ((1 + a2) + a1) / 4` (0 ULP exact on Tone3 Slot 2 LP4 & all LP2/LP4)
      * type 2 (Continuous-Order Butterworth Shelf): unified HighShelf (f0>f1) /
        LowShelf (f0<f1), `N = clamp(|g| / (3 * log2(f_hi/f_lo)), 1, MaxOrder)`,
        2-section 1st-order factorization at `wc` for N=1 (135.1 dB solo)
      * type 0 (Continuous-Order Butterworth BandShelf): dual-edge LowShelf
        (high-edge +g then low-edge -g, remainder first; 126.6 dB solo on Slot 16)
      * type 1 (Peaking EQ, AlgVersion 1 & 0): float32 impulse-invariant poles +
        3-point magnitude matching at w = 0, pi/3, 2*pi/3 with clang-order FMA
        float32 |H_ana(w)| and |A(e^{jw})|^2 solved in double + exact algebraic
        inverse 1/H_boost for cuts (17/20 a1 & 20/20 a2 at 0 ULP; 0/512 on
        Slot 18 & Slot 27).
"""

from __future__ import annotations

import array
import ctypes
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

STAGES_DIR = Path(__file__).resolve().parent
REIMPL_DIR = STAGES_DIR.parent
INTROSPECT_DEFAULT = (
    REIMPL_DIR.parent / "universal_analysis" / "introspect" / "AID37_general.json"
)
LIB_PATH = STAGES_DIR / "libstage08.dylib"
SRC_PATH = STAGES_DIR / "stage08_tone3.c"


class _Tone3SlotC(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_int),
        ("type", ctypes.c_int),
        ("gain_db", ctypes.c_float),
        ("f0", ctypes.c_float),
        ("f1_q", ctypes.c_float),
        ("f2_order", ctypes.c_float),
        ("f3", ctypes.c_float),
        ("ch_mask", ctypes.c_int),
    ]


def _load_lib() -> ctypes.CDLL:
    if not LIB_PATH.exists() or SRC_PATH.stat().st_mtime > LIB_PATH.stat().st_mtime:
        subprocess.run(
            [
                "clang", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
                "-framework", "Accelerate",
                "-o", str(LIB_PATH), str(SRC_PATH), "-lm",
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.tone3_build_coeffs.argtypes = [
        ctypes.POINTER(_Tone3SlotC),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
    ]
    lib.tone3_build_coeffs.restype = ctypes.c_int
    lib.tone3_process_4ch.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.tone3_process_4ch.restype = None
    return lib


_LIB = _load_lib()


def load_tone3_params(
    introspect_path: Path | str = INTROSPECT_DEFAULT,
    overrides: Optional[Dict[int, float]] = None,
) -> Tuple[Dict[int, float], List[int]]:
    """Load Tone3 parameter dict {param_id: val} and slot base IDs from introspection JSON."""
    with open(introspect_path) as f:
        intro = json.load(f)
    box = next(b for b in intro["boxes"] if b["name"] == "Tone3")
    params = {int(p["id"]): float(p["val"]) for p in box["params"]}
    slot_bases = [int(p["id"]) for p in box["params"] if p["name"] == "state" and int(p["id"]) < 514]
    if overrides:
        for pid, val in overrides.items():
            params[int(pid)] = float(val)
    return params, slot_bases


class Stage08Tone3:
    """Clean-room 4-channel AUToneMeister (08_Tone3) processor."""

    def __init__(
        self,
        introspect_path: Path | str = INTROSPECT_DEFAULT,
        overrides: Optional[Dict[int, float]] = None,
        sample_rate: float = 48000.0,
    ) -> None:
        self.sr = float(sample_rate)
        self.params, self.slot_bases = load_tone3_params(introspect_path, overrides)

        self.bypass = int(round(self.params.get(0, 0.0)))
        self.input_gain_db = float(self.params.get(4, 0.0))
        self.max_order = int(round(self.params.get(5, 10.0)))
        self.phase_flip_mask = int(round(self.params.get(9, 0.0)))
        self.mute_mask = int(round(self.params.get(11, 0.0)))
        self.alg_ver = int(round(self.params.get(12, 1.0)))
        self.output_gain_db = float(self.params.get(13, 0.0))

        n_slots = len(self.slot_bases)
        c_slots = (_Tone3SlotC * n_slots)()
        for i, bid in enumerate(self.slot_bases):
            c_slots[i].state = int(round(self.params[bid + 0]))
            c_slots[i].type = int(round(self.params[bid + 1]))
            c_slots[i].gain_db = self.params[bid + 2]
            c_slots[i].f0 = self.params[bid + 3]
            c_slots[i].f1_q = self.params[bid + 4]
            c_slots[i].f2_order = self.params[bid + 5]
            c_slots[i].f3 = self.params[bid + 6]
            c_slots[i].ch_mask = int(round(self.params[bid + 7]))

        max_cap = 128
        self._coeffs = (ctypes.c_double * (max_cap * 20))()
        self.n_sections = _LIB.tone3_build_coeffs(
            c_slots, n_slots, self.max_order, self.alg_ver, self.sr,
            self._coeffs, max_cap,
        )

    def process_planar(
        self,
        ch_in: Sequence[array.array],
        block_size: int = 512,
    ) -> List[array.array]:
        """Process 4 planar float32 channel arrays through 08_Tone3."""
        assert len(ch_in) == 4
        n_frames = len(ch_in[0])
        if self.bypass:
            return [array.array("f", c) for c in ch_in]

        in_buf = array.array("f")
        for c in range(4):
            assert len(ch_in[c]) == n_frames
            in_buf.extend(ch_in[c])
        out_buf = array.array("f", [0.0]) * (4 * n_frames)

        in_ptr = (ctypes.c_float * (4 * n_frames)).from_buffer(in_buf)
        out_ptr = (ctypes.c_float * (4 * n_frames)).from_buffer(out_buf)
        _LIB.tone3_process_4ch(
            self._coeffs,
            self.n_sections,
            in_ptr,
            out_ptr,
            n_frames,
            block_size,
            self.phase_flip_mask,
            self.mute_mask,
            self.input_gain_db,
            self.output_gain_db,
        )
        return [out_buf[c * n_frames : (c + 1) * n_frames] for c in range(4)]

    def process_interleaved(
        self,
        in4: array.array,
        block_size: int = 512,
    ) -> array.array:
        """Process interleaved 4-channel float32 audio through 08_Tone3."""
        assert len(in4) % 4 == 0
        n_frames = len(in4) // 4
        planar_in = [array.array("f", in4[c::4]) for c in range(4)]
        planar_out = self.process_planar(planar_in, block_size=block_size)
        out = array.array("f", [0.0]) * (4 * n_frames)
        for c in range(4):
            out[c::4] = planar_out[c]
        return out


def run_tone3(
    in4: array.array,
    block_size: int = 512,
    overrides: Optional[Dict[int, float]] = None,
    introspect_path: Path | str = INTROSPECT_DEFAULT,
    sample_rate: float = 48000.0,
) -> array.array:
    """Convenience wrapper: process interleaved 4-channel float32 audio through Tone3."""
    stage = Stage08Tone3(
        introspect_path=introspect_path,
        overrides=overrides,
        sample_rate=sample_rate,
    )
    return stage.process_interleaved(in4, block_size=block_size)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(REIMPL_DIR))
    import oracle

    stage = Stage08Tone3()
    print(f"Stage08Tone3 loaded: n_sections={stage.n_sections}, PhaseFlip=0x{stage.phase_flip_mask:x}")

    # 1. Impulse verification across multiple block sizes (steady state at frame 4096)
    print("\n=== 1. IMPULSE VERIFICATION (all 4 ch, bs = 1, 4, 8, 256, 512) ===")
    n_imp = 4096 + 512
    imp_oracle = array.array("f", [0.0]) * (4 * n_imp)
    for c in range(4):
        imp_oracle[4 * 4096 + c] = 1.0
    imp_short = array.array("f", [0.0]) * (4 * 512)
    for c in range(4):
        imp_short[c] = 1.0

    for bs in [1, 4, 8, 256, 512]:
        ref_full = oracle.run_box("Tone3", imp_oracle, in_ch=4, block_size=bs, mvsc=0.75)
        ref = ref_full[4 * 4096 : 4 * (4096 + 512)]
        pred = stage.process_interleaved(imp_short, block_size=bs)
        ch_str = []
        for c in range(4):
            cmp = oracle.compare_f32(array.array("f", ref[c::4]), array.array("f", pred[c::4]))
            ch_str.append(f"ch{c}: {cmp['snr_db']:.2f}dB (max={cmp['max_abs']:.2e})")
        print(f"  bs={bs:3d}: " + " | ".join(ch_str))

    # 2. Real audio verification (07_Comp.f32 -> 08_Tone3.f32, 613,134 frames x 4 ch = 2,452,536 samples)
    print("\n=== 2. REAL AUDIO VERIFICATION (07_Comp.f32 -> 08_Tone3.f32, 2,452,536 samples) ===")
    cap_dir = REIMPL_DIR.parent / "stage_analysis" / "captures" / "system_sounds_v075_Poff"
    in2 = oracle.read_f32(cap_dir / "07_Comp.f32")
    ref4 = oracle.read_f32(cap_dir / "08_Tone3.f32")
    n_frames = len(in2) // 2
    in_l = array.array("f", in2[0::2])
    in_r = array.array("f", in2[1::2])
    pred_planar = stage.process_planar([in_l, in_r, in_l, in_r], block_size=512)
    for c in range(4):
        ref_c = array.array("f", ref4[c::4])
        cmp_all = oracle.compare_f32(ref_c, pred_planar[c])
        cmp_ss = oracle.compare_f32(ref_c[1921:], pred_planar[c][1921:])
        print(
            f"  ch{c}: full={cmp_all['snr_db']:6.2f} dB (max_abs={cmp_all['max_abs']:.3e}) | "
            f"steady[1921:]={cmp_ss['snr_db']:6.2f} dB (max_abs={cmp_ss['max_abs']:.3e})"
        )
