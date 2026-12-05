"""Clean-room native macOS reimplementation of 03_Tone1 (AUToneMeister / tmst, 2ch).

Clean-room provenance (see probes/probe09_tone12.py):
  - Shares the native Accelerate/vDSP AUToneMeister C engine (`stages/stage08_tone3.c`
    / `stages/libstage08.dylib`).
  - Volume-independent (`mvsc = 0.0..1.0` produces 0 dB / -263 dB difference).
  - Exact two-stage architecture (all static slots first via 2-channel `vDSP_biquadm`,
    then dynamic slots in strict slot-index order):
      1. Slot 0 (`state=3, type=4`): 3rd-order Butterworth HPF @ 90.0 Hz
         (bilinear 2nd-order + 1st-order cascade in 2-ch `vDSP_biquadm`,
         block-size invariant for `bs=2..512`, 0/512 diffs on exact 1-ULP grid).
      2. Slot 1 (`state=7, type=15`): Downward dynamic peaking EQ at `f0 = 574.765 Hz`,
         `Q = 1.6`, `g = -6.0 dB`, `R = 2.0:1`, `T = -25.7483 dB`,
         per-dynamic-slot AR triplet `p616=100 ms, p617=200 ms, p618=1`:
           * Mono `L + R` sidechain (`L == -R` yields zero compression) through
             2nd-order bandpass `BP(f0, Q)`
           * Block-rate RMS `sqrt(mean(sc^2))` with asymmetric 1-pole envelope
             `exp(-block_size / (fs * tau))` when `enable_ar = 1`
           * Exact 44-knot [-100, 0] dB (step = 100/43 dB) Uniform Cubic B-Spline
             gain-transfer LUT smoothed by a 3-tier float32 `20 Hz` 2nd-order
             LPF (`DynBq3`) reproducing the exact `bs <= 3 / 4..7 / >= 8` DC bias
           * Parallel bandpass audio path `y = x + (G - 1) * BP(f0, Q)(x)`.
"""

from __future__ import annotations

import array
import ctypes
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stages.stage08_tone3 import INTROSPECT_DEFAULT, REIMPL_DIR, _LIB, _Tone3SlotC


class _ToneAuxRecC(ctypes.Structure):
    _fields_ = [
        ("target_slot", ctypes.c_int),
        ("state", ctypes.c_int),
        ("pt_a", ctypes.c_float),
        ("pt_b", ctypes.c_float),
        ("b_gain", ctypes.c_float),
        ("b_freq", ctypes.c_float),
        ("m_enable", ctypes.c_int),
        ("pt_m", ctypes.c_float),
        ("m_gain", ctypes.c_float),
        ("m_freq", ctypes.c_float),
    ]


class _ToneARTripletC(ctypes.Structure):
    _fields_ = [
        ("attack_ms", ctypes.c_float),
        ("release_ms", ctypes.c_float),
        ("enable_ar", ctypes.c_int),
    ]


def _bind_2ch_lib() -> ctypes.CDLL:
    _LIB.tone_process_2ch.argtypes = [
        ctypes.POINTER(_Tone3SlotC),
        ctypes.c_int,
        ctypes.POINTER(_ToneAuxRecC),
        ctypes.c_int,
        ctypes.POINTER(_ToneARTripletC),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
    ]
    _LIB.tone_process_2ch.restype = None
    return _LIB


_LIB2 = _bind_2ch_lib()


def load_tmst_2ch_params(
    box_name: str,
    introspect_path: Path | str = INTROSPECT_DEFAULT,
    overrides: Optional[Dict[int, float]] = None,
) -> Tuple[Dict[int, float], List[int], List[int], List[int]]:
    """Load AUToneMeister parameters, slot bases (50x10), aux bases (10x10), and AR bases (50x3)."""
    with open(introspect_path) as f:
        intro = json.load(f)
    box = next(b for b in intro["boxes"] if b["name"] == box_name)
    params = {int(p["id"]): float(p["val"]) for p in box["params"]}
    if overrides:
        for pid, val in overrides.items():
            params[int(pid)] = float(val)

    slot_bases = [14 + s * 10 for s in range(50) if (14 + s * 10) in params]
    aux_bases = [516 + i * 10 for i in range(10) if (516 + i * 10) in params]
    ar_bases = [616 + k * 3 for k in range(50) if (616 + k * 3) in params]
    return params, slot_bases, aux_bases, ar_bases


class _BaseTmst2Ch:
    """Shared 2-channel AUToneMeister processor backing 03_Tone1 and 05_Tone2."""

    BOX_NAME: str = "Tone1"

    def __init__(
        self,
        mvsc: float = 0.75,
        introspect_path: Path | str = INTROSPECT_DEFAULT,
        overrides: Optional[Dict[int, float]] = None,
        sample_rate: float = 48000.0,
    ) -> None:
        self.sr = float(sample_rate)
        self.mvsc = float(mvsc)
        self.params, self.slot_bases, self.aux_bases, self.ar_bases = load_tmst_2ch_params(
            self.BOX_NAME, introspect_path, overrides
        )

        self.bypass = int(round(self.params.get(0, 0.0)))
        self.input_gain_db = float(self.params.get(4, 0.0))
        self.max_order = int(round(self.params.get(5, 10.0)))
        self.phase_flip_mask = int(round(self.params.get(9, 0.0)))
        self.mute_mask = int(round(self.params.get(11, 0.0)))
        self.alg_ver = int(round(self.params.get(12, 1.0)))
        self.output_gain_db = float(self.params.get(13, 0.0))

        self._n_slots = len(self.slot_bases)
        self._c_slots = (_Tone3SlotC * self._n_slots)()
        for i, bid in enumerate(self.slot_bases):
            self._c_slots[i].state = int(round(self.params[bid + 0]))
            self._c_slots[i].type = int(round(self.params[bid + 1]))
            self._c_slots[i].gain_db = self.params[bid + 2]
            self._c_slots[i].f0 = self.params[bid + 3]
            self._c_slots[i].f1_q = self.params[bid + 4]
            self._c_slots[i].f2_order = self.params[bid + 5]
            self._c_slots[i].f3 = self.params[bid + 6]
            self._c_slots[i].ch_mask = int(round(self.params[bid + 7]))

        self._n_aux = len(self.aux_bases)
        self._c_aux = (_ToneAuxRecC * self._n_aux)()
        for i, bid in enumerate(self.aux_bases):
            self._c_aux[i].target_slot = int(round(self.params[bid + 0]))
            self._c_aux[i].state = int(round(self.params[bid + 1]))
            self._c_aux[i].pt_a = self.params[bid + 2]
            self._c_aux[i].pt_b = self.params[bid + 3]
            self._c_aux[i].b_gain = self.params[bid + 4]
            self._c_aux[i].b_freq = self.params[bid + 5]
            self._c_aux[i].m_enable = int(round(self.params[bid + 6]))
            self._c_aux[i].pt_m = self.params[bid + 7]
            self._c_aux[i].m_gain = self.params[bid + 8]
            self._c_aux[i].m_freq = self.params[bid + 9]

        self._n_ar = len(self.ar_bases)
        self._c_ar = (_ToneARTripletC * self._n_ar)()
        for k, bid in enumerate(self.ar_bases):
            self._c_ar[k].attack_ms = self.params[bid + 0]
            self._c_ar[k].release_ms = self.params[bid + 1]
            self._c_ar[k].enable_ar = int(round(self.params[bid + 2]))

    def process_planar(
        self,
        ch_in: Sequence[array.array],
        block_size: int = 512,
        mvsc: Optional[float] = None,
    ) -> List[array.array]:
        """Process 2 planar float32 channel arrays [L, R]."""
        assert len(ch_in) == 2
        n_frames = len(ch_in[0])
        assert len(ch_in[1]) == n_frames
        if self.bypass:
            return [array.array("f", ch_in[0]), array.array("f", ch_in[1])]

        v = self.mvsc if mvsc is None else float(mvsc)
        in_buf = array.array("f")
        in_buf.extend(ch_in[0])
        in_buf.extend(ch_in[1])
        out_buf = array.array("f", [0.0]) * (2 * n_frames)

        in_ptr = (ctypes.c_float * (2 * n_frames)).from_buffer(in_buf)
        out_ptr = (ctypes.c_float * (2 * n_frames)).from_buffer(out_buf)
        _LIB2.tone_process_2ch(
            self._c_slots,
            self._n_slots,
            self._c_aux,
            self._n_aux,
            self._c_ar,
            self._n_ar,
            v,
            self.max_order,
            self.alg_ver,
            self.sr,
            in_ptr,
            out_ptr,
            n_frames,
            block_size,
            self.phase_flip_mask,
            self.mute_mask,
            self.input_gain_db,
            self.output_gain_db,
        )
        return [out_buf[0:n_frames], out_buf[n_frames : 2 * n_frames]]

    def process_interleaved(
        self,
        in2: array.array,
        block_size: int = 512,
        mvsc: Optional[float] = None,
    ) -> array.array:
        """Process interleaved 2-channel float32 audio."""
        assert len(in2) % 2 == 0
        n_frames = len(in2) // 2
        l_out, r_out = self.process_planar(
            [array.array("f", in2[0::2]), array.array("f", in2[1::2])],
            block_size=block_size,
            mvsc=mvsc,
        )
        out = array.array("f", [0.0]) * (2 * n_frames)
        out[0::2] = l_out
        out[1::2] = r_out
        return out


class Stage03Tone1(_BaseTmst2Ch):
    """Clean-room 2-channel AUToneMeister (03_Tone1) processor."""

    BOX_NAME = "Tone1"


def run_tone1(
    in2: array.array,
    mvsc: float = 0.75,
    block_size: int = 512,
    overrides: Optional[Dict[int, float]] = None,
    introspect_path: Path | str = INTROSPECT_DEFAULT,
    sample_rate: float = 48000.0,
) -> array.array:
    """Convenience wrapper: process interleaved 2-channel float32 audio through Tone1."""
    stage = Stage03Tone1(
        mvsc=mvsc,
        introspect_path=introspect_path,
        overrides=overrides,
        sample_rate=sample_rate,
    )
    return stage.process_interleaved(in2, block_size=block_size)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(REIMPL_DIR))
    import oracle

    print("=== Stage03Tone1 verification on system_sounds across mvsc = 0.25, 0.5, 0.75, 1.0 ===")
    for vtag, v in [("v025", 0.25), ("v050", 0.50), ("v075", 0.75), ("v100", 1.00)]:
        cap = REIMPL_DIR.parent / "stage_analysis" / "captures" / f"system_sounds_{vtag}_Poff"
        in2 = oracle.read_f32(cap / "02_VirtBass.f32")
        ref = oracle.read_f32(cap / "03_Tone1.f32")
        pred = run_tone1(in2, mvsc=v, block_size=512)
        cmp = oracle.compare_f32(ref, pred)
        print(
            f"  {vtag} (mvsc={v:.2f}): SNR={cmp['snr_db']:6.2f} dB | "
            f"max_abs={cmp['max_abs']:.5f} | diffs={cmp['diffs']}/{cmp['n']}"
        )
