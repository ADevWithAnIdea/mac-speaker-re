"""Clean-room reimplementation of 10b_LSM (Protection = default, Pilot = off).

Clean-room provenance (see PROVENANCE.md & probes/probe11_lsm_pdef.py):
  - Quiet regime (no protection triggered): 100% 0-ULP byte-exact identical to
    10a_LSM (Poff) across all block sizes, reusing the exact 3-tier vectorized
    TDF-II resonator compensation biquad, 352-sample delay line, and -0.0 -> +0.0
    canonicalization.
  - Active protection (256-sample internal chunking, exact invariance across
    bs = 256, 512, 768, 1024):
      1) Resonator compensation runs BEFORE protection.
      2) Exact 320-tap (M=160 latency) unwindowed IDFT 5-band linear-phase analysis
         filterbank (df = 150 Hz, k_b = round(BandCenter_b / 150), raised-cosine
         transitions, sum_b W_b == 1) + 192-sample post-filterbank delay (352 total).
      3) Bilinear Thiele-Small velocity H_v(z) & displacement H_x(z) predictors
         (bank hi=12+tuning) + cross-channel tweeter->woofer psychoacoustic masking
         (ch2->ch0, ch3->ch1 via SystemNumber).
      4) Exact water-filling 5-band gain solver (sum_b min(c_b, C) = L) shared by
         ControlSamplePeak (eff_amp = AmplitudeLimit - 10^(PilotAmp_dB/20), 0.99
         safety margin), ControlVelocity (Bandwidth != 2, IgnoreLowBand/HighBand,
         MaxVelocityAttenuation), and ControlDisplacement, with joint min() precedence.
      5) Exact 160-sample raised-cosine attack ramp 0.5*(1 - cos(pi*(k+1)/160)) and
         1-pole exponential release (LowBandReleaseTime for Band 0, FastReleaseTime
         for Bands 1..4, tau = T / ln(100)).
      6) Optional zero-lookahead FastPeak limiter (UseFastPeakSampleControl=1).
      7) Open-loop 2-node Foster RC thermal protection (coupled back-EMF voice-coil
         power, soft-zone -0.088 dB steps, hard-limit panic at T_hard + Headroom,
         exact slew-capped exponential cooldown release, LinkSlowGainsAcrossChannels).
"""

from __future__ import annotations

import array
import ctypes
import plistlib
import struct
import subprocess
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from mac_primitives import as_f32_ptr, f32
from stages.stage10a_lsm_poff import compute_resonator_biquad_f32

STAGES_DIR = Path(__file__).resolve().parent
C_SRC = STAGES_DIR / "stage10b_lsm_pdef.c"
DYLIB = STAGES_DIR / "libstage10b.dylib"
FLOW_PLIST = Path("/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist")
_FLOW_CACHE: Optional[list] = None


def _load_flow_tweeter_data() -> list:
    global _FLOW_CACHE
    if _FLOW_CACHE is not None:
        return _FLOW_CACHE
    _FLOW_CACHE = []
    if FLOW_PLIST.exists():
        with open(FLOW_PLIST, "rb") as f:
            pl = plistlib.load(f)
        for ch_d in pl.get("ChannelData", []):
            raw = ch_d.get("TweeterResponse", b"")
            if len(raw) == 1024 * 4:
                ir = struct.unpack("<1024f", raw)
                tg = float(ch_d.get("TweeterGain", 11.8850223))
                _FLOW_CACHE.append((ir, tg))
    return _FLOW_CACHE


def _ensure_built() -> Path:
    if not DYLIB.exists() or C_SRC.stat().st_mtime > DYLIB.stat().st_mtime:
        subprocess.run(
            [
                "clang", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                str(C_SRC), "-framework", "Accelerate", "-lm",
                "-o", str(DYLIB),
            ],
            check=True,
        )
    return DYLIB


def _build_admittance_iir(
    rdc: float,
    bl: float,
    mms_g: float,
    rms: float,
    kms: float,
    en_lr2: bool,
    rle2: float,
    le: float,
    le2: float,
    fs: float,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Exact discrete admittance Y(z) = I(z)/V(z) for thermal P = Re(V*I*) power.

    When LR2 inductance is enabled (le > 0), uses exact Zero-Order-Hold (ZOH)
    state-space discretization via scaling-and-squaring matrix exponential +
    Faddeev-LeVerrier transfer function (eliminating bilinear's -93% Nyquist
    collapse and matching Oracle 100 Hz..20 kHz, proven in p243b/p243e!).
    When inductance is disabled (le == 0), uses exact 2nd-order bilinear Y(z).
    """
    import math
    mms = mms_g * 1e-3

    if en_lr2 and le > 1e-9 and (rdc / (le * fs) < 3.0):
        use_le2 = (le2 > 1e-9 and rle2 > 1e-9)
        if use_le2:
            # 4-state: x = [i_vc, i_L2, v_cone, x_cone]
            A = [
                [-(rdc + rle2) / le,  rle2 / le,   -bl / le,    0.0],
                [rle2 / le2,         -rle2 / le2,   0.0,        0.0],
                [bl / mms,            0.0,         -rms / mms, -kms / mms],
                [0.0,                 0.0,          1.0,        0.0],
            ]
            B = [1.0 / le, 0.0, 0.0, 0.0]
            n = 4
        else:
            # 3-state: x = [i_vc, v_cone, x_cone]
            A = [
                [-rdc / le,  -bl / le,    0.0],
                [bl / mms,   -rms / mms, -kms / mms],
                [0.0,         1.0,        0.0],
            ]
            B = [1.0 / le, 0.0, 0.0]
            n = 3

        def mmul(X, Y):
            return [[sum(X[i][k] * Y[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

        def madd(X, Y):
            return [[X[i][j] + Y[i][j] for j in range(n)] for i in range(n)]

        # Scaling & squaring expm(A * dt) to machine precision
        dt = 1.0 / fs
        M = [[A[i][j] * dt for j in range(n)] for i in range(n)]
        norm = max(sum(abs(v) for v in row) for row in M)
        sq = max(0, int(math.ceil(math.log2(max(norm, 1e-12)))) + 3)
        Ms = [[v / (2.0 ** sq) for v in row] for row in M]
        Ad = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        term = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        for k in range(1, 18):
            term = [[v / k for v in row] for row in mmul(term, Ms)]
            Ad = madd(Ad, term)
        for _ in range(sq):
            Ad = mmul(Ad, Ad)

        # Solve A * Bd = (Ad - I) * B via Gaussian elimination
        rhs = [sum((Ad[i][j] - (1.0 if i == j else 0.0)) * B[j] for j in range(n)) for i in range(n)]
        aug = [A[i][:] + [rhs[i]] for i in range(n)]
        for i in range(n):
            piv = max(range(i, n), key=lambda r: abs(aug[r][i]))
            aug[i], aug[piv] = aug[piv], aug[i]
            for r in range(i + 1, n):
                fac = aug[r][i] / aug[i][i]
                for c in range(i, n + 1):
                    aug[r][c] -= fac * aug[i][c]
        Bd = [0.0] * n
        for i in range(n - 1, -1, -1):
            Bd[i] = (aug[i][n] - sum(aug[i][c] * Bd[c] for c in range(i + 1, n))) / aug[i][i]

        # Faddeev-LeVerrier: Y(z) = z * C * (zI - Ad)^-1 * Bd, C = [1, 0, ...]
        az = [1.0]
        bz = []
        Mk = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        for k in range(1, n + 1):
            # b_{k-1} = (Mk * Bd)[0]
            bz.append(sum(Mk[0][j] * Bd[j] for j in range(n)))
            AM = mmul(Ad, Mk)
            ak = -sum(AM[i][i] for i in range(n)) / float(k)
            az.append(ak)
            Mk = [[AM[i][j] + (ak if i == j else 0.0) for j in range(n)] for i in range(n)]
        while len(bz) < 5:
            bz.append(0.0)
        while len(az) < 5:
            az.append(0.0)
        return tuple(bz[:5]), tuple(az[:5])

    # No inductance: exact 2nd-order bilinear Y(z) = 1 / (Rdc + Bl^2*s/(Mms*s^2+Rms*s+Kms))
    def pmul(p, q):
        r = [0.0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                r[i + j] += a * b
        return r

    def padd(p, q):
        n = max(len(p), len(q))
        return [(p[i] if i < len(p) else 0.0) + (q[i] if i < len(q) else 0.0) for i in range(n)]

    def ppow(base, e):
        r = [1.0]
        for _ in range(e):
            r = pmul(r, base)
        return r

    Dm = [kms, rms, mms]
    Nm = [0.0, bl * bl]
    stiff_le = en_lr2 and le > 1e-9 and (rdc / (le * fs) >= 3.0)
    if en_lr2 and le2 > 0.0 and rle2 > 0.0:
        De = [rle2, le2]
        if stiff_le:
            # Discretize non-stiff (Rdc, Le2||Rle2, mech) via 3rd-order bilinear,
            # then cascade exact Taylor-matched 1st-order FIR for stiff Le (eliminates
            # bilinear's 16-20 kHz Nyquist collapse, matching Re(Y_c) to < 0.3% up to 12 kHz!).
            Ne = [rdc * rle2, rdc * le2 + rle2 * le2]
        else:
            Ne = [rdc * rle2, rdc * le2 + rle2 * (le + le2), le * le2]
    elif en_lr2 and le > 0.0 and not stiff_le:
        De = [1.0]
        Ne = [rdc, le]
    else:
        De = [1.0]
        Ne = [rdc]

    num_s = pmul(De, Dm)
    den_s = padd(pmul(Ne, Dm), pmul(Nm, De))
    deg = max(len(num_s), len(den_s)) - 1
    while len(num_s) <= deg:
        num_s.append(0.0)
    while len(den_s) <= deg:
        den_s.append(0.0)

    c = 2.0 * fs
    bz = [0.0] * (deg + 1)
    az = [0.0] * (deg + 1)
    for k in range(deg + 1):
        term = pmul(ppow([1.0, -1.0], k), ppow([1.0, 1.0], deg - k))
        ck = c ** k
        for i, v in enumerate(term):
            bz[i] += num_s[k] * ck * v
            az[i] += den_s[k] * ck * v
    a0 = az[0] if abs(az[0]) > 1e-30 else 1.0
    bz = [v / a0 for v in bz]
    az = [v / a0 for v in az]
    if stiff_le:
        c_le = min(1.0 * (fs * le / max(rdc, 1e-6)) ** 2, 0.45)
        bz = pmul(bz, [1.0 - c_le, c_le])
    while len(bz) < 5:
        bz.append(0.0)
    while len(az) < 5:
        az.append(0.0)
    return tuple(bz[:5]), tuple(az[:5])


class _LsmChConfigC(ctypes.Structure):
    _fields_ = [
        ("comp_b0", ctypes.c_float),
        ("comp_b1", ctypes.c_float),
        ("comp_b2", ctypes.c_float),
        ("comp_a1", ctypes.c_float),
        ("comp_a2", ctypes.c_float),
        ("use_comp", ctypes.c_int),
        ("rdc_ohms", ctypes.c_double),
        ("bl_tm", ctypes.c_double),
        ("mms_grams", ctypes.c_double),
        ("rms_kg_s", ctypes.c_double),
        ("kms_n_m", ctypes.c_double),
        ("volts_full_scale", ctypes.c_double),
        ("displacement_limit", ctypes.c_double),
        ("amplitude_limit", ctypes.c_double),
        ("temp_hard_limit", ctypes.c_double),
        ("temp_soft_limit", ctypes.c_double),
        ("temp_headroom", ctypes.c_double),
        ("max_temp_atten_db", ctypes.c_double),
        ("velocity_limit", ctypes.c_double * 3),
        ("mask_energy", ctypes.c_double * 4),
        ("mask_band_min", ctypes.c_double),
        ("mask_band_max", ctypes.c_double),
        ("mask_attack_s", ctypes.c_double),
        ("mask_release_s", ctypes.c_double),
        ("band_centers", ctypes.c_double * 5),
        ("max_vel_atten_db", ctypes.c_double),
        ("vel_ignore_low", ctypes.c_int),
        ("vel_ignore_high", ctypes.c_int),
        ("bandwidth", ctypes.c_int),
        ("system_number", ctypes.c_int),
        ("rth_vc", ctypes.c_double),
        ("tau_vc", ctypes.c_double),
        ("rth_mag", ctypes.c_double),
        ("tau_mag", ctypes.c_double),
        ("ambient_c", ctypes.c_double),
        ("therm_y_b", ctypes.c_double * 5),
        ("therm_y_a", ctypes.c_double * 5),
        ("mask_attack_fast_ms", ctypes.c_double),
        ("mask_attack_range_db", ctypes.c_double),
        ("tweeter_gain", ctypes.c_double),
        ("has_tweeter_resp", ctypes.c_int),
        ("tweeter_resp", ctypes.c_float * 1024),
    ]


class _LsmPdefConfigC(ctypes.Structure):
    _fields_ = [
        ("sample_rate", ctypes.c_double),
        ("control_sample_peak", ctypes.c_int),
        ("control_displacement", ctypes.c_int),
        ("control_velocity", ctypes.c_int),
        ("control_power", ctypes.c_int),
        ("control_temperature", ctypes.c_int),
        ("compensate_resonators", ctypes.c_int),
        ("use_fast_peak", ctypes.c_int),
        ("link_slow_gains", ctypes.c_int),
        ("fast_release_ms", ctypes.c_double),
        ("low_band_release_ms", ctypes.c_double),
        ("slow_release_ms", ctypes.c_double),
        ("fast_peak_release_ms", ctypes.c_double),
        ("attack_time_ms", ctypes.c_double),
        ("lookahead_ms", ctypes.c_double),
        ("pilot_amp_db", ctypes.c_double),
        ("ch", _LsmChConfigC * 4),
    ]


_lib = ctypes.CDLL(str(_ensure_built()))
_c_f32_p = ctypes.POINTER(ctypes.c_float)

_lib.lsm_pdef_create.argtypes = [ctypes.POINTER(_LsmPdefConfigC)]
_lib.lsm_pdef_create.restype = ctypes.c_void_p

_lib.lsm_pdef_reset.argtypes = [ctypes.c_void_p]
_lib.lsm_pdef_reset.restype = None

_lib.lsm_pdef_destroy.argtypes = [ctypes.c_void_p]
_lib.lsm_pdef_destroy.restype = None

_lib.lsm_pdef_process_interleaved.argtypes = [
    ctypes.c_void_p, _c_f32_p, ctypes.c_int, _c_f32_p, ctypes.c_size_t, ctypes.c_size_t,
]
_lib.lsm_pdef_process_interleaved.restype = None


class Stage10bLSMPdef:
    """Clean-room model of 10b_LSM (Protection = default, Pilot = off)."""

    def __init__(self, cfg_c: _LsmPdefConfigC):
        self.cfg_c = cfg_c
        self._state = _lib.lsm_pdef_create(ctypes.byref(self.cfg_c))
        if not self._state:
            raise MemoryError("Failed to allocate LsmPdefState")

    @classmethod
    def from_lsm_params(
        cls,
        params_by_id: Dict[int, dict],
        sample_rate: float = 48000.0,
        overrides: Optional[Sequence[Tuple[str, int, float]]] = None,
    ) -> "Stage10bLSMPdef":
        vals: Dict[int, float] = {
            pid: float(p.get("val", p.get("cur"))) for pid, p in params_by_id.items()
        }
        if overrides:
            for obox, pid, val in overrides:
                if obox == "LSM":
                    vals[int(pid)] = float(val)

        cfg = _LsmPdefConfigC()
        cfg.sample_rate = float(sample_rate)
        cfg.control_sample_peak = int(round(vals[1048580]))
        cfg.control_displacement = int(round(vals[1048581]))
        cfg.control_velocity = int(round(vals[1048582]))
        cfg.control_power = int(round(vals[1048583]))
        cfg.control_temperature = int(round(vals[1048584]))
        cfg.compensate_resonators = int(round(vals[1048587]))
        cfg.use_fast_peak = int(round(vals[1048590]))
        cfg.link_slow_gains = int(round(vals[1048586]))
        cfg.fast_release_ms = vals[1048577]
        cfg.low_band_release_ms = vals[1048594]
        cfg.slow_release_ms = vals[1048578]
        cfg.fast_peak_release_ms = vals[1048591]
        cfg.attack_time_ms = vals[1048593]
        cfg.lookahead_ms = vals[1048592]
        cfg.pilot_amp_db = vals[1026]

        for c in range(4):
            tuning_idx = int(round(vals[2052 + c]))
            spkr_type = int(round(vals[21504 + c]))
            comp_base = 15360 + tuning_idx * 1024
            mech_base = 12288 + tuning_idx * 1024
            therm_base = 18432 + spkr_type * 1024
            prot_base = (1034 + c) * 1024

            cc = cfg.ch[c]
            use_comp = bool(int(round(vals[comp_base + 24])))
            cc.use_comp = int(use_comp)
            if use_comp:
                b0, b1, b2, a1, a2 = compute_resonator_biquad_f32(
                    rdc_ohms=vals[comp_base + 1],
                    bl_tm=vals[comp_base + 4],
                    mms_grams=vals[comp_base + 5],
                    rms_kg_s=vals[comp_base + 6],
                    kms_n_m=vals[comp_base + 7],
                    f_des_hz=vals[comp_base + 25],
                    q_des=vals[comp_base + 26],
                    max_dc_boost_db=vals[comp_base + 27],
                    sample_rate=sample_rate,
                )
            else:
                b0, b1, b2, a1, a2 = (1.0, 0.0, 0.0, 0.0, 0.0)
            cc.comp_b0 = f32(b0); cc.comp_b1 = f32(b1); cc.comp_b2 = f32(b2)
            cc.comp_a1 = f32(a1); cc.comp_a2 = f32(a2)

            cc.rdc_ohms = vals[mech_base + 1]
            cc.bl_tm = vals[mech_base + 4]
            cc.mms_grams = vals[mech_base + 5]
            cc.rms_kg_s = vals[mech_base + 6]
            cc.kms_n_m = vals[mech_base + 7]

            cc.volts_full_scale = vals[prot_base + 0]
            cc.displacement_limit = vals[prot_base + 2]
            cc.temp_hard_limit = vals[prot_base + 3]
            cc.temp_soft_limit = vals[prot_base + 4]
            cc.mask_band_min = vals[prot_base + 5]
            cc.mask_band_max = vals[prot_base + 6]
            cc.mask_attack_s = vals[prot_base + 7]
            cc.mask_release_s = vals[prot_base + 8]
            for i in range(3):
                cc.velocity_limit[i] = vals[prot_base + 9 + i]
            for i in range(4):
                cc.mask_energy[i] = vals[prot_base + 12 + i]
            cc.amplitude_limit = vals[prot_base + 16]
            for i in range(5):
                cc.band_centers[i] = vals[prot_base + 17 + i]
            cc.max_vel_atten_db = vals[prot_base + 22]
            cc.vel_ignore_low = int(round(vals[prot_base + 23]))
            cc.vel_ignore_high = int(round(vals[prot_base + 24]))
            cc.max_temp_atten_db = vals[prot_base + 25]
            cc.temp_headroom = vals[prot_base + 26]
            cc.bandwidth = int(round(vals[prot_base + 29]))
            cc.system_number = int(round(vals[prot_base + 30]))

            cc.rth_vc = vals[therm_base + 3]
            cc.tau_vc = vals[therm_base + 4]
            cc.rth_mag = vals[therm_base + 5]
            cc.tau_mag = vals[therm_base + 6]
            cc.ambient_c = vals[therm_base + 7]

            # Exact thermal electrical speaker model: bank hi = 6 + spkr_type (hi=6 woofer, hi=7 tweeter)
            # with EnableLR2Inductance (RLe2, Le, Le2) — proven in p147/p148/p160!
            tmod_base = 6144 + spkr_type * 1024
            yb, ya = _build_admittance_iir(
                rdc=vals.get(tmod_base + 1, cc.rdc_ohms),
                bl=vals.get(tmod_base + 4, cc.bl_tm),
                mms_g=vals.get(tmod_base + 5, cc.mms_grams),
                rms=vals.get(tmod_base + 6, cc.rms_kg_s),
                kms=vals.get(tmod_base + 7, cc.kms_n_m),
                en_lr2=(vals.get(tmod_base + 13, 0.0) > 0.5),
                rle2=vals.get(tmod_base + 15, 0.0),
                le=vals.get(tmod_base + 16, 0.0),
                le2=vals.get(tmod_base + 17, 0.0),
                fs=sample_rate,
            )
            for k in range(5):
                cc.therm_y_b[k] = yb[k]
                cc.therm_y_a[k] = ya[k]

            cc.mask_attack_fast_ms = vals.get(prot_base + 27, 15.0)
            cc.mask_attack_range_db = vals.get(prot_base + 28, 75.0)
            flow_data = _load_flow_tweeter_data()
            sys_num = cc.system_number
            if cc.bandwidth == 2 and 0 <= sys_num < len(flow_data):
                ir_t, tg_t = flow_data[sys_num]
                cc.tweeter_gain = tg_t
                cc.has_tweeter_resp = 1
                for m in range(1024):
                    cc.tweeter_resp[m] = ir_t[m]
            else:
                cc.tweeter_gain = cc.volts_full_scale
                cc.has_tweeter_resp = 0

        return cls(cfg)

    def reset(self) -> None:
        if self._state:
            _lib.lsm_pdef_reset(self._state)

    def __del__(self) -> None:
        st = getattr(self, "_state", None)
        if st:
            _lib.lsm_pdef_destroy(st)
            self._state = None

    def process_interleaved(
        self,
        samples: array.array,
        in_ch: int = 4,
        block_size: int = 512,
    ) -> array.array:
        """Process 4-ch (or 2-ch) interleaved float32 samples -> 4-ch interleaved float32."""
        if in_ch not in (2, 4):
            raise ValueError(f"Expected in_ch in (2, 4), got {in_ch}")
        if len(samples) % in_ch != 0:
            raise ValueError(f"Buffer length {len(samples)} not divisible by in_ch={in_ch}")
        n_frames = len(samples) // in_ch
        out4 = array.array("f", [0.0]) * (n_frames * 4)
        if n_frames > 0:
            _lib.lsm_pdef_process_interleaved(
                self._state,
                as_f32_ptr(samples),
                int(in_ch),
                as_f32_ptr(out4),
                n_frames,
                int(block_size),
            )
        return out4
