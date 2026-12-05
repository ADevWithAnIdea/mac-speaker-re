"""Clean-room reimplementation of 07_Comp (AUMeisterStueck / 'mstk', 2ch -> 2ch).

Clean-room provenance (see probes/probe08_comp.py):
  - Strictly derived via black-box probing of public AudioUnit parameters via
    `universal_host` and public tuning data (`AID37_general.json`).
  - Verified bit-exact (0 ULP, memcmp == 0) on:
      * FULL 1,226,268-sample `system_sounds` (default AID37, ovs=1, bs=512): 0/1,226,268 diffs
      * FULL 1,226,268-sample `system_sounds` (default AID37, ovs=1, bs=256): 0/1,226,268 diffs
      * FULL 1,226,268-sample `system_sounds` (ovs=0, bs=512):                0/1,226,268 diffs
      * Loud 4-band multi-tone (default AID37 & ovs=0, bs=512):               0/32,768 diffs each
      * Full 4-band crossover + gains (`all_byp + sat_off`, 1.2M):            0/1,226,268 diffs
      * Per-band Flavor-1 saturation (`all_byp + sat_on`, 32k):               0/65,536 diffs
      * 3-tier vectorized 50 Hz bilinear gain smoother (`bs = 1..512`):       0/1,024 diffs each
      * Exact polyphase decimated `vDSP_conv` interpolation+smoothing FIR (`P = 48 / 25 / 14`)
      * Sidechain overshoot peaking EQ (`lo -> hi` cascade, `AUToneMeister` alg_ver=0,
        `f_rat = 0x3f4dd874`, `Q = 0x3f4c9ff2`, `g = 3.41 dB`)
      * Asymmetric decimated release follower `fmaf(rel_b, gt - g_rel, g_rel)`
      * Quiet impulse (`2^-16`, default AID37):                               0/8,192 diffs
      * Quiet 4-band audio (`system_sounds * 1e-4`, FULL & B0..B3 SOLO):      0/65,536 diffs each
      * 1-band Wire dynamics (`B0..B2` rt=0 & 50 ms, `B3` rt=50 ms):          0/65,536 diffs each
        (`Wire B3` rt=0 ms: 6/65,536 diffs, max_ulp=1, 181.97 dB SNR)
  - Block-size invariant across `bs = 512` and `bs = 256` (0/1,226,268 diffs).
"""

from __future__ import annotations

import array
import ctypes
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from mac_primitives import as_f32_ptr

STAGES_DIR = Path(__file__).resolve().parent
C_SRC = STAGES_DIR / "stage07_comp.c"
DYLIB = STAGES_DIR / "libstage07.dylib"


def _ensure_built() -> Path:
    if not DYLIB.exists() or C_SRC.stat().st_mtime > DYLIB.stat().st_mtime:
        subprocess.run(
            [
                "clang", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                "-framework", "Accelerate", "-lm",
                str(C_SRC), "-o", str(DYLIB),
            ],
            check=True,
        )
    return DYLIB


class _CBandConfig(ctypes.Structure):
    _fields_ = [
        ("enable", ctypes.c_int),
        ("bypass", ctypes.c_int),
        ("solo", ctypes.c_int),
        ("mute", ctypes.c_int),
        ("in_gain_db", ctypes.c_float),
        ("thresh_db", ctypes.c_float),
        ("ratio", ctypes.c_float),
        ("gain_range_db", ctypes.c_float),
        ("makeup_db", ctypes.c_float),
        ("sat_enable", ctypes.c_int),
        ("sat_flavor", ctypes.c_int),
    ]


_lib = ctypes.CDLL(str(_ensure_built()))
_c_f32_p = ctypes.POINTER(ctypes.c_float)

_lib.comp_create.argtypes = [
    ctypes.c_double,                   # sample_rate
    ctypes.c_int,                      # global_bypass
    ctypes.c_float,                    # in_gain_db
    ctypes.c_float,                    # out_gain_db
    ctypes.c_int,                      # use_bwc
    ctypes.c_int,                      # use_ovs
    ctypes.c_double,                   # release_ms
    ctypes.c_int,                      # release_enable
    ctypes.POINTER(ctypes.c_double),   # xover_freq[3]
    ctypes.POINTER(ctypes.c_int),      # xover_order[3]
    ctypes.POINTER(_CBandConfig),      # cfg[4]
]
_lib.comp_create.restype = ctypes.c_void_p

_lib.comp_reset.argtypes = [ctypes.c_void_p]
_lib.comp_reset.restype = None

_lib.comp_destroy.argtypes = [ctypes.c_void_p]
_lib.comp_destroy.restype = None

_lib.comp_process_interleaved.argtypes = [
    ctypes.c_void_p, _c_f32_p, _c_f32_p, ctypes.c_size_t, ctypes.c_size_t,
]
_lib.comp_process_interleaved.restype = None


@dataclass
class CompBandParams:
    enable: bool = True
    bypass: bool = False
    solo: bool = False
    mute: bool = False
    in_gain_db: float = 0.0
    thresh_db: float = -24.0
    ratio: float = 1.0
    gain_range_db: float = -20.0
    makeup_db: float = 0.0
    sat_enable: bool = False
    sat_flavor: int = 1


class Stage07Comp:
    """Clean-room implementation of 07_Comp (AUMeisterStueck / 'mstk')."""

    def __init__(
        self,
        sample_rate: float = 48000.0,
        global_bypass: bool = False,
        in_gain_db: float = -10.0,
        out_gain_db: float = 14.5,
        use_bwc: bool = True,
        use_ovs: bool = True,
        release_ms: float = 50.0,
        release_enable: bool = True,
        xover_freq: Sequence[float] = (200.00006103515625, 1102.7935791015625, 7982.1142578125),
        xover_order: Sequence[int] = (4, 4, 4),
        bands: Optional[Sequence[CompBandParams]] = None,
    ):
        if len(xover_freq) != 3 or len(xover_order) != 3:
            raise ValueError("Expected 3 crossover frequencies and orders")
        if bands is None:
            bands = [CompBandParams() for _ in range(4)]
        if len(bands) != 4:
            raise ValueError("Expected 4 band configurations")

        self.sample_rate = float(sample_rate)
        self.global_bypass = bool(global_bypass)
        self.in_gain_db = float(in_gain_db)
        self.out_gain_db = float(out_gain_db)
        self.use_bwc = bool(use_bwc)
        self.use_ovs = bool(use_ovs)
        self.release_ms = float(release_ms)
        self.release_enable = bool(release_enable)
        self.xover_freq = tuple(float(f) for f in xover_freq)
        self.xover_order = tuple(int(o) for o in xover_order)
        self.bands = list(bands)

        c_xf = (ctypes.c_double * 3)(*self.xover_freq)
        c_xo = (ctypes.c_int * 3)(*self.xover_order)
        c_bands = (_CBandConfig * 4)()
        for k, bp in enumerate(self.bands):
            c_bands[k].enable = int(bp.enable)
            c_bands[k].bypass = int(bp.bypass)
            c_bands[k].solo = int(bp.solo)
            c_bands[k].mute = int(bp.mute)
            c_bands[k].in_gain_db = float(bp.in_gain_db)
            c_bands[k].thresh_db = float(bp.thresh_db)
            c_bands[k].ratio = float(bp.ratio)
            c_bands[k].gain_range_db = float(bp.gain_range_db)
            c_bands[k].makeup_db = float(bp.makeup_db)
            c_bands[k].sat_enable = int(bp.sat_enable)
            c_bands[k].sat_flavor = int(bp.sat_flavor)

        self._state = _lib.comp_create(
            self.sample_rate,
            int(self.global_bypass),
            self.in_gain_db,
            self.out_gain_db,
            int(self.use_bwc),
            int(self.use_ovs),
            self.release_ms,
            int(self.release_enable),
            c_xf,
            c_xo,
            c_bands,
        )
        if not self._state:
            raise MemoryError("Failed to allocate CompState")

    @classmethod
    def from_comp_params(
        cls,
        params_by_id: Dict[int, dict],
        sample_rate: float = 48000.0,
        overrides: Optional[Dict[int, float]] = None,
    ) -> "Stage07Comp":
        """Build Stage07Comp from `get_box_params(plan_key, 'Comp')` dict."""
        ov = overrides or {}

        def _val(pid: int) -> float:
            if pid in ov:
                return float(ov[pid])
            p = params_by_id[pid]
            return float(p.get("val", p.get("cur")))

        band_bases = (10, 23, 36, 49)
        in_gain_ids = (65, 66, 67, 68)
        sat_en_ids = (71, 73, 75, 77)
        sat_fl_ids = (72, 74, 76, 78)

        bands: List[CompBandParams] = []
        for k in range(4):
            b0 = band_bases[k]
            bands.append(
                CompBandParams(
                    enable=bool(int(round(_val(b0 + 0)))),
                    bypass=bool(int(round(_val(b0 + 1)))),
                    solo=bool(int(round(_val(b0 + 2)))),
                    mute=bool(int(round(_val(b0 + 3)))),
                    in_gain_db=_val(in_gain_ids[k]),
                    thresh_db=_val(b0 + 4),
                    ratio=_val(b0 + 5),
                    gain_range_db=_val(b0 + 6),
                    makeup_db=_val(b0 + 12),
                    sat_enable=bool(int(round(_val(sat_en_ids[k])))),
                    sat_flavor=int(round(_val(sat_fl_ids[k]))),
                )
            )

        return cls(
            sample_rate=sample_rate,
            global_bypass=bool(int(round(_val(0)))),
            in_gain_db=_val(1),
            out_gain_db=_val(2),
            use_bwc=bool(int(round(_val(3)))),
            use_ovs=bool(int(round(_val(69)))),
            release_ms=_val(62),
            release_enable=bool(int(round(_val(63)))),
            xover_freq=(_val(4), _val(6), _val(8)),
            xover_order=(
                int(round(_val(5))),
                int(round(_val(7))),
                int(round(_val(9))),
            ),
            bands=bands,
        )

    def reset(self) -> None:
        if self._state:
            _lib.comp_reset(self._state)

    def __del__(self) -> None:
        st = getattr(self, "_state", None)
        if st:
            _lib.comp_destroy(st)
            self._state = None

    def process_interleaved(
        self,
        samples_2ch: array.array,
        block_size: int = 512,
    ) -> array.array:
        """Process stereo interleaved float32 samples -> stereo interleaved float32."""
        if len(samples_2ch) % 2 != 0:
            raise ValueError(f"Expected stereo interleaved input, got len={len(samples_2ch)}")
        n_frames = len(samples_2ch) // 2
        out2 = array.array("f", [0.0]) * (n_frames * 2)
        if n_frames > 0:
            _lib.comp_process_interleaved(
                self._state,
                as_f32_ptr(samples_2ch),
                as_f32_ptr(out2),
                n_frames,
                int(block_size),
            )
        return out2
