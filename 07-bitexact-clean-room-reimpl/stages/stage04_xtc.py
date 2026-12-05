"""Clean-room bit-exact (0 ULP / memcmp == 0) reimplementation of 04_XTC (axtc) using native macOS Accelerate/vDSP primitives.

Clean-room provenance (see probes/probe05_xtc.py):
  - Filter synthesis from tuning plist `DspLibXTC_customFilterDictionary['Setup_0']['W']` (0 ULP on both h_new and h_old):
      * W11, W12 are raw-deflate (wbits=-15) compressed 512-bin float32 complex arrays (N_fft=1024, Ntaps=95).
      * Delay: `delay = ceilf(95 * gd_pct / 100 - 0.5)`, `delay_f = ((float)delay / sr) * sr`.
      * Linear phase: `ph[k] = exp(-j * 2*pi * k * delay_f / 1024)` (double -> float), `ph[0] = (1, (-1)^delay)`.
      * Crossover & Mix (float32, compiled with `-ffp-contract=off` so L mix is non-FMA):
          Mhp = 1/(1 + expf(hp_o * logf(hp_f / f))), Mlp = 1 - 1/(1 + expf(lp_o * logf(lp_f / f))),
          M[k] = (mix_pct / 100) * (Mhp * Mlp), E11 = M*W11 + (1 - M), E12 = M*W12.
      * Phase apply `vDSP_zvmul(E, PH)`, DC `r[0] = (1 or 0)`, Nyquist `i[0] = sign(i[511]) * hypotf(r[511], i[511])`.
      * 64-byte aligned `vDSP_DFT_zrop(1024, INVERSE)` -> `vDSP_ztoc` -> `vDSP_vsmul(1/1024)`.
      * Length-95 Tukey window (`N1=94`, `c_tuk = (float)(2*pi / (double)alpha)`) + exact DC preservation
        via `vDSP_sve`: `dc = (vDSP_sve(h1k, 1024) - vDSP_sve(h_win, 95)) / 95`.
  - Convolver (0 ULP on Mix=0% identity AND steady-state audio across bs=64..1024):
      * 64-byte aligned `vDSP_DFT_zrop` (N = 640 = 5 * 2^7, smallest vDSP_DFT valid length >= 512 + 95).
      * Overlap-save with 640-sample shift buffer `[prev_(640-n) | curr_n]`, internal chunking `<= 512`.
      * Filter placed at `hoff = 512` (`[zeros(512) | h[0..94] | zeros(33)]`), pre-scaled by `1/2560`.
      * Complex multiply via `vDSP_zvmul(X, H)`, separate IFFTs summed via `vDSP_vadd`, valid output at `roff = 512 - n`.
  - Startup crossfades (0 ULP across ALL 1,226,268 floats of system_sounds for bs=64, 128, 256, 512):
      * Step `step = (1.0f / sr) / (cf_ms / 1000.0f)` (`0x395a740d` at 100ms/48kHz), length 4801 (`0..4800` inclusive).
      * Per chunk (64-byte aligned): `sd = 1.0f - su`; `vDSP_vrampmul2(yB, &su, +step)` + `vDSP_vrampmuladd2(yA, &sd, -step)`.
      * CF1 (`0..4800`): AU default-param `h_old` -> AID37 preset `h_new`.
      * CF2 (post-init `BypassMode` write): starts at `ceil(4801/bs)*bs`, crossfading active `h_new` -> zero-history `h_new`.
"""

from __future__ import annotations

import array
import ctypes
import json
import plistlib
import subprocess
import zlib
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent
C_SRC = ROOT / "stage04_xtc.c"
DYLIB = ROOT / "libstage04.dylib"

INVESTIGATION_ROOT = Path("/Users/user/gravity/audio_investigation")
PLANS_DIR = INVESTIGATION_ROOT / "universal_analysis" / "plans"
INTROSPECT_DIR = INVESTIGATION_ROOT / "universal_analysis" / "introspect"


def _ensure_built() -> Path:
    if not DYLIB.exists() or C_SRC.stat().st_mtime > DYLIB.stat().st_mtime:
        subprocess.run(
            [
                "clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared",
                str(C_SRC), "-framework", "Accelerate", "-o", str(DYLIB),
            ],
            check=True,
        )
    return DYLIB


_lib = ctypes.CDLL(str(_ensure_built()))
_fp = ctypes.POINTER(ctypes.c_float)

_lib.stage04_synth_taps.argtypes = (
    [_fp] * 4
    + [ctypes.c_float] * 9
    + [ctypes.c_int, ctypes.c_int]
    + [_fp, _fp]
)
_lib.stage04_process_planar.argtypes = (
    [_fp] * 4
    + [ctypes.c_size_t, ctypes.c_size_t]
    + [_fp] * 4
    + [ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int]
)


def _as_f32_array(vals: Sequence[float]) -> array.array:
    if isinstance(vals, array.array) and vals.typecode == "f":
        return vals
    return array.array("f", vals)


def _f32_ptr(arr: array.array):
    return (ctypes.c_float * len(arr)).from_buffer(arr)


def load_w_from_austrip(strip_path: Path | str, box_name: str = "XTC", setup_key: str = "Setup_0") -> Tuple[array.array, array.array, array.array, array.array]:
    """Load uncompressed float32 (W11real, W11imag, W12real, W12imag) from an Apple .austrip plist."""
    with open(strip_path, "rb") as f:
        strip = plistlib.load(f)
    for eff in strip["strips"][0]["effects"]:
        if eff.get("displayname") == box_name:
            W = eff["aupreset"]["DspLibXTC_customFilterDictionary"][setup_key]["W"]
            compressed = bool(W.get("WDataIsCompressed", True))
            out = []
            for key in ("W11real", "W11imag", "W12real", "W12imag"):
                val = W[key]
                if compressed and isinstance(val, (bytes, bytearray)):
                    raw = zlib.decompress(val, -15)
                    arr = array.array("f")
                    arr.frombytes(raw)
                else:
                    arr = array.array("f", val)
                out.append(arr)
            return out[0], out[1], out[2], out[3]
    raise KeyError(f"Box {box_name!r} not found in {strip_path}")


def synth_xtc_taps(
    W11r: array.array,
    W11i: array.array,
    W12r: array.array,
    W12i: array.array,
    lp_f: float = 9000.0,
    lp_o: float = 4.0,
    hp_f: float = 800.0,
    hp_o: float = 4.0,
    tukey_alpha: float = 0.19882813096046448,
    gd_pct: float = 10.479999542236328,
    mix_pct: float = 50.0,
    gain_trim_db: float = 0.0,
    sample_rate: float = 48000.0,
    bypass_xover: bool = False,
    bypass_fir_opt: bool = False,
) -> Tuple[array.array, array.array]:
    """Synthesize bit-exact (0 ULP) 95-tap (h_same, h_cross) float32 impulse responses from W and AU params."""
    W11r_a, W11i_a = _as_f32_array(W11r), _as_f32_array(W11i)
    W12r_a, W12i_a = _as_f32_array(W12r), _as_f32_array(W12i)
    assert len(W11r_a) == 512 and len(W11i_a) == 512 and len(W12r_a) == 512 and len(W12i_a) == 512
    h_same = array.array("f", [0.0]) * 95
    h_cross = array.array("f", [0.0]) * 95
    _lib.stage04_synth_taps(
        _f32_ptr(W11r_a), _f32_ptr(W11i_a),
        _f32_ptr(W12r_a), _f32_ptr(W12i_a),
        float(lp_f), float(lp_o), float(hp_f), float(hp_o),
        float(tukey_alpha), float(gd_pct), float(mix_pct),
        float(gain_trim_db), float(sample_rate),
        1 if bypass_xover else 0,
        1 if bypass_fir_opt else 0,
        _f32_ptr(h_same), _f32_ptr(h_cross),
    )
    return h_same, h_cross


class Stage04XTC:
    """Clean-room bit-exact 04_XTC (`axtc`) processor backed by native Accelerate/vDSP_DFT_zrop(N=640)."""

    def __init__(
        self,
        W11r: Sequence[float],
        W11i: Sequence[float],
        W12r: Sequence[float],
        W12i: Sequence[float],
        params: Optional[Dict[int, float]] = None,
        def_params: Optional[Dict[int, float]] = None,
        sample_rate: float = 48000.0,
    ):
        self.W11r = _as_f32_array(W11r)
        self.W11i = _as_f32_array(W11i)
        self.W12r = _as_f32_array(W12r)
        self.W12i = _as_f32_array(W12i)
        self.sr = float(sample_rate)

        p = {
            0: 2.0,
            2: 0.0,
            3: 0.0,
            4: 9000.0,
            5: 4.0,
            6: 800.0,
            7: 4.0,
            13: 0.19882813096046448,
            14: 10.479999542236328,
            18: 50.0,
            21: 0.0,
            22: 100.0,
        }
        if params:
            p.update({int(k): float(v) for k, v in params.items()})
        self.params = p

        dp = {
            2: 0.0,
            3: 0.0,
            4: 10000.0,
            5: 4.0,
            6: 900.0,
            7: 2.0,
            13: 1.0,
            14: 50.0,
            18: 75.0,
            21: 0.0,
        }
        if def_params:
            dp.update({int(k): float(v) for k, v in def_params.items()})
        self.def_params = dp

        self.cf_ms = float(self.params[22])
        self.cf_len = int(round(self.cf_ms * self.sr / 1000.0))

        self.h_same, self.h_cross = synth_xtc_taps(
            self.W11r, self.W11i, self.W12r, self.W12i,
            lp_f=p[4], lp_o=p[5], hp_f=p[6], hp_o=p[7],
            tukey_alpha=p[13], gd_pct=p[14], mix_pct=p[18],
            gain_trim_db=p[21], sample_rate=self.sr,
            bypass_xover=bool(round(p[2])), bypass_fir_opt=bool(round(p[3])),
        )
        self.h_same_old, self.h_cross_old = synth_xtc_taps(
            self.W11r, self.W11i, self.W12r, self.W12i,
            lp_f=dp[4], lp_o=dp[5], hp_f=dp[6], hp_o=dp[7],
            tukey_alpha=dp[13], gd_pct=dp[14], mix_pct=dp[18],
            gain_trim_db=dp[21], sample_rate=self.sr,
            bypass_xover=bool(round(dp[2])), bypass_fir_opt=bool(round(dp[3])),
        )

    @classmethod
    def from_plan(cls, plan_key: str = "AID37_general", box_name: str = "XTC", sample_rate: float = 48000.0) -> "Stage04XTC":
        """Construct Stage04XTC purely from tuning plist + introspect metadata."""
        with open(PLANS_DIR / f"{plan_key}.json", "r") as f:
            plan = json.load(f)
        W11r, W11i, W12r, W12i = load_w_from_austrip(plan["strip_path"], box_name=box_name)
        with open(INTROSPECT_DIR / f"{plan_key}.json", "r") as f:
            intro = json.load(f)
        params: Dict[int, float] = {}
        def_params: Dict[int, float] = {}
        for b in intro["boxes"]:
            if b["name"] == box_name:
                for p in b["params"]:
                    pid = int(p["id"])
                    params[pid] = float(p.get("val", p.get("cur", 0.0)))
                    def_params[pid] = float(p.get("def", params[pid]))
                break
        return cls(W11r, W11i, W12r, W12i, params=params, def_params=def_params, sample_rate=sample_rate)

    def process_planar(
        self,
        in_l: array.array,
        in_r: array.array,
        block_size: int = 512,
        startup_crossfade: bool = True,
        post_init_second_crossfade: bool = True,
    ) -> Tuple[array.array, array.array]:
        """Process planar float32 stereo buffers through the bit-exact vDSP_DFT_zrop(N=640) convolver."""
        in_l_a = _as_f32_array(in_l)
        in_r_a = _as_f32_array(in_r)
        n_frames = len(in_l_a)
        assert len(in_r_a) == n_frames
        out_l = array.array("f", [0.0]) * n_frames
        out_r = array.array("f", [0.0]) * n_frames

        if int(round(self.params.get(0, 2.0))) == 0:
            return array.array("f", in_l_a), array.array("f", in_r_a)

        _lib.stage04_process_planar(
            _f32_ptr(in_l_a), _f32_ptr(in_r_a),
            _f32_ptr(out_l), _f32_ptr(out_r),
            n_frames, block_size,
            _f32_ptr(self.h_same_old), _f32_ptr(self.h_cross_old),
            _f32_ptr(self.h_same), _f32_ptr(self.h_cross),
            float(self.cf_ms), float(self.sr),
            1 if startup_crossfade else 0,
            1 if post_init_second_crossfade else 0,
        )
        return out_l, out_r

    def process_interleaved(
        self,
        samples: array.array,
        n_ch: int = 2,
        block_size: int = 512,
        startup_crossfade: bool = True,
        post_init_second_crossfade: bool = True,
    ) -> array.array:
        """Process interleaved float32 stereo buffer."""
        assert n_ch == 2, f"04_XTC expects stereo (2ch), got {n_ch}"
        buf = _as_f32_array(samples)
        in_l = array.array("f", buf[0::2])
        in_r = array.array("f", buf[1::2])
        out_l, out_r = self.process_planar(
            in_l, in_r,
            block_size=block_size,
            startup_crossfade=startup_crossfade,
            post_init_second_crossfade=post_init_second_crossfade,
        )
        out = array.array("f", [0.0]) * len(buf)
        out[0::2] = out_l
        out[1::2] = out_r
        return out
