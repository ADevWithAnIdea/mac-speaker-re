#!/usr/bin/env python3
"""
Clean-room 10-stage analytical/fitted Python+NumPy regenerator for AID37
(macOS builtin_speaker_out, protection off, pilot off).

Every stage is built strictly from public AU parameter metadata + black-box
input/output measurements (ZERO Apple binary inspection/decompilation).

Evaluates BOTH:
  1) Stage-isolated (teacher-forced: real macOS tap k-1 -> clean-room stage k -> vs real macOS tap k)
  2) End-to-end chained (00_in -> stages 1..10 -> vs real macOS taps 01..10)
on held-out realistic audio (speech, music_synth, system_sounds) at mvsc = 0.5 and 1.0.
"""
import ctypes
import json
import os
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/stage_analysis"
CAP = os.path.join(BASE, "captures")
ISO = os.path.join(BASE, "isolated")
RES = os.path.join(BASE, "results")
SR = 48000

# Load C helper for fast sample-by-sample IIR / envelopes
_lib = ctypes.CDLL(os.path.join(BASE, "libdsp_fast.dylib"))
_dp = ctypes.POINTER(ctypes.c_double)

_lib.biquad_run.argtypes = [_dp, _dp, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
_lib.dyn_peaking_run.argtypes = [_dp, _dp, _dp, _dp, _dp, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]
_lib.dyn_lowshelf_run.argtypes = [_dp, _dp, _dp, _dp, _dp, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]
_lib.env_rms_ar_db.argtypes = [_dp, _dp, _dp, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
_lib.norm_gain_db.argtypes = [_dp, _dp, _dp, ctypes.c_int, ctypes.c_double, _dp, _dp, ctypes.c_int]
_lib.lookahead_limiter_run.argtypes = [_dp, _dp, _dp, _dp, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]


def _ptr(a):
    return a.ctypes.data_as(_dp)


def biquad_filter(x, b, a):
    x = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty_like(x)
    if x.ndim == 1:
        _lib.biquad_run(_ptr(x), _ptr(out), len(x), b[0], b[1], b[2], a[1], a[2])
    else:
        for c in range(x.shape[1]):
            col = np.ascontiguousarray(x[:, c], dtype=np.float64)
            oc = np.empty_like(col)
            _lib.biquad_run(_ptr(col), _ptr(oc), len(col), b[0], b[1], b[2], a[1], a[2])
            out[:, c] = oc
    return out


def sos_filter(x, sos):
    y = np.asarray(x, dtype=np.float64).copy()
    for b, a in sos:
        y = biquad_filter(y, b, a)
    return y


def fft_convolve_causal(x, h):
    """Exact causal linear convolution of (N, C) or (N,) with 1D FIR h, truncated to len(x)."""
    N = x.shape[0]
    M = len(h)
    nfft = 1 << int(np.ceil(np.log2(N + M - 1)))
    H = np.fft.rfft(np.asarray(h, dtype=np.float64), n=nfft)
    if x.ndim == 1:
        return np.fft.irfft(np.fft.rfft(x.astype(np.float64), n=nfft) * H, n=nfft)[:N]
    out = np.empty_like(x, dtype=np.float64)
    for c in range(x.shape[1]):
        out[:, c] = np.fft.irfft(np.fft.rfft(x[:, c].astype(np.float64), n=nfft) * H, n=nfft)[:N]
    return out


def butter_sos(fc, order, btype="low", sr=SR):
    K = np.tan(np.pi * fc / sr)
    sos = []
    N = int(round(order))
    if N % 2 == 1:
        if btype == "low":
            b0 = K / (1.0 + K); b1 = b0; a1 = (K - 1.0) / (1.0 + K)
        else:
            b0 = 1.0 / (1.0 + K); b1 = -b0; a1 = (K - 1.0) / (1.0 + K)
        sos.append(([b0, b1, 0.0], [1.0, a1, 0.0]))
    for k in range(N // 2):
        alpha_p = 2.0 * np.sin((2 * k + 1) * np.pi / (2 * N))
        K2 = K * K
        norm = 1.0 / (1.0 + alpha_p * K + K2)
        b = [K2 * norm, 2.0 * K2 * norm, K2 * norm] if btype == "low" else [norm, -2.0 * norm, norm]
        a = [1.0, 2.0 * (K2 - 1.0) * norm, (1.0 - alpha_p * K + K2) * norm]
        sos.append((b, a))
    return sos


def lr4_pair(fc, sr=SR):
    """4th-order Linkwitz-Riley LP and HP pair (two cascaded 2nd-order Butterworth)."""
    lp2 = butter_sos(fc, 2, "low", sr)
    hp2 = butter_sos(fc, 2, "high", sr)
    return lp2 + lp2, hp2 + hp2


def rbj_bandpass(f0, Q, sr=SR):
    """Constant 0-dB peak gain bandpass (for dynamic EQ sidechain)."""
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * Q)
    c = np.cos(w0)
    a0 = 1.0 + alpha
    return [alpha / a0, 0.0, -alpha / a0], [1.0, -2.0 * c / a0, (1.0 - alpha) / a0]


def dyn_peaking_band(x, f0, Q, thresh_db, ratio, max_gain_db, atk_ms, rel_ms, thresh_offset=-1.5):
    """
    Apply a single AUToneMeister dynamic peaking EQ band (type 15 downward).
    Sidechain: bandpass at (f0, Q) -> stereo-linked attack/release RMS detector (dBFS).
    """
    N = x.shape[0]
    bp_b, bp_a = rbj_bandpass(f0, Q)
    sc = biquad_filter(x, bp_b, bp_a)
    scL = np.ascontiguousarray(sc[:, 0], dtype=np.float64)
    scR = np.ascontiguousarray(sc[:, 1], dtype=np.float64)
    env_db = np.empty(N, dtype=np.float64)
    _lib.env_rms_ar_db(_ptr(scL), _ptr(scR), _ptr(env_db), N, atk_ms, rel_ms, SR, 1e-12)

    t_rms = thresh_db + thresh_offset
    slope = 1.0 - 1.0 / max(ratio, 1.001)
    excess = np.maximum(0.0, env_db - t_rms)
    g_db = np.clip(-slope * excess, max_gain_db, 0.0)

    xL = np.ascontiguousarray(x[:, 0], dtype=np.float64)
    xR = np.ascontiguousarray(x[:, 1], dtype=np.float64)
    oL = np.empty(N, dtype=np.float64)
    oR = np.empty(N, dtype=np.float64)
    _lib.dyn_peaking_run(_ptr(xL), _ptr(xR), _ptr(oL), _ptr(oR), _ptr(g_db), N, f0, Q, SR)
    return np.column_stack([oL, oR])


def dyn_lowshelf_band(x, f0, Q, thresh_db, ratio, max_cut_db, atk_ms, rel_ms):
    """
    Apply AUToneMeister Slot 8 (type 17) dynamic low-shelf pull-down.
    Quiet static IR already contains the mvsc-morphed low-shelf boost (+3.5 dB at v100, +7.6 dB at v050);
    when low-band energy exceeds threshold, dynamically pulls the low-shelf down toward 0 dB.
    """
    N = x.shape[0]
    sc = sos_filter(x, butter_sos(f0, 2, "low"))
    scL = np.ascontiguousarray(sc[:, 0], dtype=np.float64)
    scR = np.ascontiguousarray(sc[:, 1], dtype=np.float64)
    env_db = np.empty(N, dtype=np.float64)
    _lib.env_rms_ar_db(_ptr(scL), _ptr(scR), _ptr(env_db), N, atk_ms, rel_ms, SR, 1e-12)

    t_rms = thresh_db - 1.5
    slope = 1.0 - 1.0 / max(ratio, 1.001)
    excess = np.maximum(0.0, env_db - t_rms)
    g_db = np.clip(-slope * excess, -max_cut_db, 0.0)

    xL = np.ascontiguousarray(x[:, 0], dtype=np.float64)
    xR = np.ascontiguousarray(x[:, 1], dtype=np.float64)
    oL = np.empty(N, dtype=np.float64)
    oR = np.empty(N, dtype=np.float64)
    _lib.dyn_lowshelf_run(_ptr(xL), _ptr(xR), _ptr(oL), _ptr(oR), _ptr(g_db), N, f0, Q, SR)
    return np.column_stack([oL, oR])


# =============================================================================
# STAGE IMPLEMENTATIONS (100% CLEAN-ROOM)
# =============================================================================
class AID37CleanRoomPipeline:
    def __init__(self):
        # Load measured black-box probe tables & LTI impulse responses
        with open(os.path.join(RES, "03_deep_id.json")) as f:
            self.deep = json.load(f)
        self.xtc_ir = np.load(os.path.join(RES, "xtc_ir.npz"))
        self.tone3_ir = np.load(os.path.join(RES, "tone3_ir.npz"))["h"]
        self.cfhf_ir = np.load(os.path.join(RES, "cfhf_ir.npz"))["h"]
        # Normalize cfhf_ir to unity DC (since saturator already applies +0.1012 dB = 1.011727x)
        self.cfhf_ir = self.cfhf_ir.astype(np.float64) / np.sum(self.cfhf_ir)

        # Load quiet Tone2 IRs across mvsc = 0.0, 0.1, ..., 1.0 (for static volume-morphed EQ)
        a40 = 10.0 ** (-40.0 / 20.0)
        self.tone2_static_irs = {}
        for vi in range(11):
            p = os.path.join(ISO, f"Tone2__impulse_LR_m40_v{vi*10:03d}.f32")
            y = np.fromfile(p, dtype=np.float32).reshape(-1, 2)[4800:4800+4096, 0].astype(np.float64) / a40
            self.tone2_static_irs[vi / 10.0] = y

        # Load measured black-box VirtBass dry 2x2 symmetric LTI impulse response (from vb_dry_imp_L.f32)
        vb_dry_L = np.fromfile(os.path.join(BASE, "probes_deep", "vb_dry_imp_L.f32"), dtype=np.float32).reshape(-1, 2)
        self.vb_hLL = vb_dry_L[4800:4800+2048, 0].astype(np.float64) / a40
        self.vb_hRL = vb_dry_L[4800:4800+2048, 1].astype(np.float64) / a40

        # AUVolumeTaper exact 17-point table from CustomCurve_0..16
        self.taper_grid_db = np.array([
            -63.5, -46.9476, -37.8181, -29.7513, -25.7843, -22.4406, -20.0914, -16.9915,
            -15.2184, -13.0622, -11.4469, -10.0656, -8.33814, -6.60816, -4.71946, -3.23231, 0.0
        ], dtype=np.float64)

        # Norm steady-state LUT from 03_deep_id.json
        nc = self.deep["Norm_steady_curve"]
        self.norm_lut_in = np.ascontiguousarray([r["in_dBFS"] for r in nc], dtype=np.float64)
        self.norm_lut_g = np.ascontiguousarray([r["g_6_7.8s"] for r in nc], dtype=np.float64)

        # Comp 4-band static curves from 03_deep_id.json (subtract quiet gain to get delta gain_reduction dB)
        self.comp_luts = []
        for key in ["B0_100Hz", "B1_500Hz", "B2_3000Hz", "B3_12000Hz"]:
            rows = self.deep["Comp_deep"]["curves"][key]
            in_lv = np.array([r["in_rms_dBFS"] for r in rows], dtype=np.float64)
            g_tot = np.array([r["gain_dB"] for r in rows], dtype=np.float64)
            g_red = g_tot - g_tot[0]  # 0 dB at quiet, negative under compression
            self.comp_luts.append((in_lv, g_red))

        # Comp quiet solo-band IRs (exact LR4 crossover + per-band input/makeup + global -10/+14.5 dB)
        cb = np.load(os.path.join(RES, "comp_band_irs.npz"))
        self.comp_band_irs = [cb["b0"][:2048].astype(np.float64),
                              cb["b1"][:2048].astype(np.float64),
                              cb["b2"][:2048].astype(np.float64),
                              cb["b3"][:2048].astype(np.float64)]

        # LSM exact fitted biquad
        self.lsm_b = self.deep["LSM_biquad"]["b"]
        self.lsm_a = self.deep["LSM_biquad"]["a"]

    # Stage 1: Norm (144-sample lookahead + stereo-linked broadband loudness gain)
    def stage_01_norm(self, x):
        N = x.shape[0]
        # 80 Hz 2nd-order sidechain high-pass
        hp_sos = butter_sos(80.0, 2, "high")
        sc = sos_filter(x, hp_sos)
        scL = np.ascontiguousarray(sc[:, 0], dtype=np.float64)
        scR = np.ascontiguousarray(sc[:, 1], dtype=np.float64)
        g_db = np.empty(N, dtype=np.float64)
        _lib.norm_gain_db(_ptr(scL), _ptr(scR), _ptr(g_db), N, SR,
                          _ptr(self.norm_lut_in), _ptr(self.norm_lut_g), len(self.norm_lut_in))
        g_lin = 10.0 ** (g_db / 20.0)
        # Apply 144-sample lookahead delay to audio, multiply by g_lin
        out = np.zeros((N, 2), dtype=np.float64)
        lat = 144
        out[lat:, 0] = x[:-lat, 0] * g_lin[lat:]
        out[lat:, 1] = x[:-lat, 1] * g_lin[lat:]
        return out

    # Stage 2: VirtBass (exact 2x2 dry crossover IR + odd-harmonic ALC bass generator)
    def stage_02_virtbass(self, x):
        N = x.shape[0]
        fc = 119.653
        f_hi = 374.981
        # Exact 2x2 symmetric LTI dry path (stereo HPF above 120 Hz + mono-summed LPF below 120 Hz, includes 2-sample delay & 7th-order phase!)
        dryL = fft_convolve_causal(x[:, 0], self.vb_hLL) + fft_convolve_causal(x[:, 1], self.vb_hRL)
        dryR = fft_convolve_causal(x[:, 0], self.vb_hRL) + fft_convolve_causal(x[:, 1], self.vb_hLL)

        # Wet odd-harmonic path with ALC (mono sum -> 120 Hz LPF -> ALC -> tanh -> 120-375 Hz 5th-order BP -> 2-sample delay)
        # Note: negative sign restores exact ~0 deg phase alignment with the 7th-order dry crossover (measured on bass_sines.wav)
        mono = 0.5 * (x[:, 0] + x[:, 1])
        bass = sos_filter(mono, butter_sos(fc, 7, "low"))
        env_db = np.empty(N, dtype=np.float64)
        b_arr = np.ascontiguousarray(bass, dtype=np.float64)
        _lib.env_rms_ar_db(_ptr(b_arr), _ptr(b_arr), _ptr(env_db), N, 5.0, 60.0, SR, 1e-12)
        env = 10.0 ** (env_db / 20.0)
        # ALC keeps drive constant above -24 dBFS (calibrated from 60 Hz ALC probe)
        alc_gain = np.minimum(1.0 / (env + 1e-9), 10.0 ** (24.0 / 20.0))
        driven = bass * alc_gain * 1.45
        nl = np.tanh(driven)
        wet_raw = nl / (alc_gain + 1e-9)
        wet = -1.75 * sos_filter(sos_filter(wet_raw, butter_sos(fc, 5, "high")), butter_sos(f_hi, 5, "low"))
        wet_d = np.zeros(N, dtype=np.float64)
        wet_d[2:] = wet[:-2]

        return np.column_stack([dryL + wet_d, dryR + wet_d])

    # Stage 3: Tone1 (90 Hz 3rd-order Butter HPF + 574.765 Hz dynamic peaking EQ)
    def stage_03_tone1(self, x, mvsc=1.0):
        y = sos_filter(x, butter_sos(90.0, 3, "high"))
        y = dyn_peaking_band(y, f0=574.765, Q=1.6, thresh_db=-25.7483,
                             ratio=2.0, max_gain_db=-6.0, atk_ms=100.0, rel_ms=200.0, thresh_offset=-1.5)
        return y

    # Stage 4: XTC (exact 96-tap symmetric 2x2 FIR)
    def stage_04_xtc(self, x):
        hLL = self.xtc_ir["hLL"][:256]
        hRL = self.xtc_ir["hRL"][:256]
        yL = fft_convolve_causal(x[:, 0], hLL) + fft_convolve_causal(x[:, 1], hRL)
        yR = fft_convolve_causal(x[:, 0], hRL) + fft_convolve_causal(x[:, 1], hLL)
        return np.column_stack([yL, yR])

    # Stage 5: Tone2 (volume-morphed static EQ + 6 dynamic EQ bands: 5 peaking + 1 low-shelf)
    def stage_05_tone2(self, x, mvsc=1.0):
        mv = float(np.clip(mvsc, 0.0, 1.0))
        idx = mv * 10.0
        i0 = min(int(np.floor(idx)), 9)
        frac = idx - i0
        h_static = (1.0 - frac) * self.tone2_static_irs[i0 / 10.0] + frac * self.tone2_static_irs[(i0 + 1) / 10.0]
        y = fft_convolve_causal(x, h_static)

        # Apply the 6 dynamic EQ bands (attack=20ms, release=100ms)
        # Slot 8 (type 17 dynamic low-shelf): f0 morphed 374 -> 360 Hz, quiet boost +7.6 dB @ v050 / +3.5 dB @ v100
        f0_s8 = 360.0 + (1.0 - mv) * 28.0
        max_pull_s8 = 3.53 + (1.0 - mv) * 8.2
        y = dyn_lowshelf_band(y, f0_s8, 0.55, -14.6952, 2.5, max_pull_s8, 20.0, 100.0)
        # 5 downward dynamic peaking bands (type 15)
        y = dyn_peaking_band(y, 1910.01, 1.6, -23.6782, 2.0, -2.0, 20.0, 100.0)
        y = dyn_peaking_band(y, 948.35, 2.0, -17.0722, 2.0, -2.58862, 20.0, 100.0)
        y = dyn_peaking_band(y, 120.133, 2.0, -22.9793, 3.0, -6.0, 20.0, 100.0)
        y = dyn_peaking_band(y, 206.547, 3.0, -27.771, 2.5, -2.55896, 20.0, 100.0)
        y = dyn_peaking_band(y, 610.572, 2.0, -20.0, 2.0, -2.0, 20.0, 100.0)
        return y

    # Stage 6: AUVolumeTaper (exact 17-point piecewise-linear dB curve)
    def stage_06_taper(self, x, mvsc=1.0):
        pos = float(np.clip(mvsc, 0.0, 1.0)) * 16.0
        i0 = min(int(np.floor(pos)), 15)
        frac = pos - i0
        g_db = (1.0 - frac) * self.taper_grid_db[i0] + frac * self.taper_grid_db[i0 + 1]
        return x * (10.0 ** (g_db / 20.0))

    # Stage 7: Comp (4-band LR4 crossover + stereo-linked soft-knee compression per band)
    def stage_07_comp(self, x):
        N = x.shape[0]
        # Bandwidth-comp + overshoot-comp detector offset calibrated from stepped_pink vs pure-sine probes (+2.2 dB)
        pb_gains_db = [6.76, 6.13, 5.09, 3.32]
        bw_offset_db = [2.2, 2.2, 1.8, 2.0]
        out = np.zeros((N, 2), dtype=np.float64)
        for bi in range(4):
            xb = fft_convolve_causal(x, self.comp_band_irs[bi])
            ref_scale = 10.0 ** (-pb_gains_db[bi] / 20.0)
            sL = np.ascontiguousarray(xb[:, 0] * ref_scale, dtype=np.float64)
            sR = np.ascontiguousarray(xb[:, 1] * ref_scale, dtype=np.float64)
            env_db = np.empty(N, dtype=np.float64)
            _lib.env_rms_ar_db(_ptr(sL), _ptr(sR), _ptr(env_db), N, 3.0, 50.0, SR, 1e-12)
            det_db = env_db + bw_offset_db[bi]
            in_lv, g_red = self.comp_luts[bi]
            gr_db = np.interp(det_db, in_lv, g_red)
            above = det_db > in_lv[-1]
            if np.any(above):
                slope = (g_red[-1] - g_red[-2]) / (in_lv[-1] - in_lv[-2])
                gr_db[above] = np.maximum(-20.0, g_red[-1] + slope * (det_db[above] - in_lv[-1]))
            g_lin = 10.0 ** (gr_db / 20.0)
            out[:, 0] += xb[:, 0] * g_lin
            out[:, 1] += xb[:, 1] * g_lin
        return out

    # Stage 8: Tone3 (4-channel LTI crossover + per-driver EQ, LW/RW phase-flipped)
    def stage_08_tone3(self, x2):
        # EQSplit -> toneJoin: L -> ch 0,2; R -> ch 1,3
        x4 = np.column_stack([x2[:, 0], x2[:, 1], x2[:, 0], x2[:, 1]])
        out = np.empty_like(x4, dtype=np.float64)
        for c in range(4):
            out[:, c] = fft_convolve_causal(x4[:, c], self.tone3_ir[:4096, c])
        return out

    # Stage 9: ControlFreakLF (ch 0,1) + ControlFreakHF (ch 2,3)
    def _cubic_sat(self, x, max_sat_db):
        # Exact fitted waveshaper: y(x) = 1.011727*x - 0.048515*x^3 for |x| <= x_lim
        # Beyond max_sat linear drive, clamp ratio
        a1 = 1.011727
        a3 = 0.048515
        if max_sat_db <= 1.5:
            # LF clamps saturation gain floor at ~0.9533 beyond |x| ~ 1.1
            xc = np.clip(x, -1.10, 1.10)
            y = a1 * xc - a3 * (xc ** 3)
            over = np.abs(x) > 1.10
            y[over] = x[over] * 0.9533
            return y
        else:
            # HF continues smooth cubic up to saturation knee (~2.0)
            xc = np.clip(x, -2.4, 2.4)
            return a1 * xc - a3 * (xc ** 3)

    def stage_09_controlfreak(self, x4):
        N = x4.shape[0]
        # LF: 24-sample lookahead stereo-linked limiter (Threshold -3 dB = 0.70795, rel ~ 10 ms) + cubic sat (max 1 dB)
        lfL = np.ascontiguousarray(x4[:, 0], dtype=np.float64)
        lfR = np.ascontiguousarray(x4[:, 1], dtype=np.float64)
        oL = np.empty(N, dtype=np.float64)
        oR = np.empty(N, dtype=np.float64)
        # Note: limiter keeps peaks at ~ -3.5 dBFS after waveshaper; threshold_lin = 10^(-3.0/20)
        _lib.lookahead_limiter_run(_ptr(lfL), _ptr(lfR), _ptr(oL), _ptr(oR), N, 24, 10.0 ** (-3.0 / 20.0), 8.0, SR)
        oL = self._cubic_sat(oL, 1.0)
        oR = self._cubic_sat(oR, 1.0)

        # HF: 24-sample lookahead stereo-linked limiter (Threshold -6 dB) + 24-sample linear-phase LPF + cubic sat (max 6 dB)
        hfL = np.ascontiguousarray(x4[:, 2], dtype=np.float64)
        hfR = np.ascontiguousarray(x4[:, 3], dtype=np.float64)
        hL = np.empty(N, dtype=np.float64)
        hR = np.empty(N, dtype=np.float64)
        _lib.lookahead_limiter_run(_ptr(hfL), _ptr(hfR), _ptr(hL), _ptr(hR), N, 24, 10.0 ** (-6.0 / 20.0), 8.0, SR)
        hL = fft_convolve_causal(hL, self.cfhf_ir)
        hR = fft_convolve_causal(hR, self.cfhf_ir)
        hL = self._cubic_sat(hL, 6.0)
        hR = self._cubic_sat(hR, 6.0)
        return np.column_stack([oL, oR, hL, hR])

    # Stage 10: LSM (protection off, pilot off: exact 352-sample delay + woofer biquad)
    def stage_10_lsm(self, x4):
        N = x4.shape[0]
        out = np.zeros((N, 4), dtype=np.float64)
        d = 352
        out[d:, 0] = biquad_filter(x4[:-d, 0], self.lsm_b, self.lsm_a)
        out[d:, 1] = biquad_filter(x4[:-d, 1], self.lsm_b, self.lsm_a)
        out[d:, 2] = x4[:-d, 2]
        out[d:, 3] = x4[:-d, 3]
        return out


# =============================================================================
# METRICS: WAVEFORM SNR / RESIDUAL + THIRD-OCTAVE MAGNITUDE ERROR
# =============================================================================
THIRD_OCT_CENTERS = [
    50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
    1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000
]


def eval_pair(pred, ref):
    """Compute time-domain SNR (dB), waveform residual (dB), and third-octave mag error (mean/max |dB|).
    Trims first 5120 samples (106.7 ms) so XTC's 100 ms post-init CrossfadeDuration transient is excluded."""
    p = np.asarray(pred, dtype=np.float64)[5120:]
    r = np.asarray(ref, dtype=np.float64)[5120:]
    num = np.linalg.norm(p - r)
    den = np.linalg.norm(r) + 1e-15
    res_db = float(20.0 * np.log10((num + 1e-15) / den))
    snr_db = -res_db

    # Third-octave magnitude error pooled across channels (active bands within 45 dB of channel broadband energy)
    N = len(r)
    freqs = np.fft.rfftfreq(N, 1.0 / SR)
    P = np.abs(np.fft.rfft(p, axis=0)) ** 2
    R = np.abs(np.fft.rfft(r, axis=0)) ** 2
    tot_R = np.sum(R, axis=0) + 1e-24
    errs = []
    for fc in THIRD_OCT_CENTERS:
        f_lo = fc * (2.0 ** (-1.0 / 6.0))
        f_hi = fc * (2.0 ** (1.0 / 6.0))
        m = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(m):
            continue
        ep = np.sum(P[m], axis=0)
        er = np.sum(R[m], axis=0)
        for c in range(r.shape[1]):
            # Only score bands with meaningful signal energy (> -45 dB relative to channel total)
            if er[c] > tot_R[c] * 1e-4:
                errs.append(abs(10.0 * np.log10((ep[c] + 1e-24) / (er[c] + 1e-24))))
    mean_oct = float(np.mean(errs)) if errs else 0.0
    max_oct = float(np.max(errs)) if errs else 0.0
    return {
        "snr_dB": round(snr_db, 2),
        "res_dB": round(res_db, 2),
        "oct3_mean_dB": round(mean_oct, 4),
        "oct3_max_dB": round(max_oct, 4),
    }


def main():
    pipe = AID37CleanRoomPipeline()
    clips = ["speech", "music_synth", "system_sounds"]
    vols = [("v050", 0.5), ("v100", 1.0)]
    tap_specs = [
        ("00_in", 2), ("01_Norm", 2), ("02_VirtBass", 2), ("03_Tone1", 2),
        ("04_XTC", 2), ("05_Tone2", 2), ("06_AUVolumeTaper", 2), ("07_Comp", 2),
        ("08_Tone3", 4), ("09_ControlFreak", 4), ("10_LSM", 4),
    ]

    all_res = {"stage_isolated": {}, "end_to_end": {}}

    for clip in clips:
        for vtag, mvsc in vols:
            key = f"{clip}_{vtag}"
            tdir = os.path.join(CAP, f"{key}_Poff")
            taps = {}
            for name, ch in tap_specs:
                taps[name] = np.fromfile(os.path.join(tdir, f"{name}.f32"), dtype=np.float32).reshape(-1, ch).astype(np.float64)

            stages = [
                ("01_Norm",         lambda x: pipe.stage_01_norm(x)),
                ("02_VirtBass",     lambda x: pipe.stage_02_virtbass(x)),
                ("03_Tone1",        lambda x: pipe.stage_03_tone1(x, mvsc)),
                ("04_XTC",          lambda x: pipe.stage_04_xtc(x)),
                ("05_Tone2",        lambda x: pipe.stage_05_tone2(x, mvsc)),
                ("06_AUVolumeTaper",lambda x: pipe.stage_06_taper(x, mvsc)),
                ("07_Comp",         lambda x: pipe.stage_07_comp(x)),
                ("08_Tone3",        lambda x: pipe.stage_08_tone3(x)),
                ("09_ControlFreak", lambda x: pipe.stage_09_controlfreak(x)),
                ("10_LSM",          lambda x: pipe.stage_10_lsm(x)),
            ]

            iso_m = {}
            e2e_m = {}
            cur_e2e = taps["00_in"]
            for i, (sname, fn) in enumerate(stages):
                prev_name = tap_specs[i][0]
                # Stage-isolated (real previous tap -> stage)
                y_iso = fn(taps[prev_name])
                iso_m[sname] = eval_pair(y_iso, taps[sname])
                # End-to-end chained
                cur_e2e = fn(cur_e2e)
                e2e_m[sname] = eval_pair(cur_e2e, taps[sname])

            all_res["stage_isolated"][key] = iso_m
            all_res["end_to_end"][key] = e2e_m

            print(f"\n================ {key} (mvsc={mvsc}) ================")
            print(f"  {'Stage':18s} | {'ISO SNR':>8s} {'ISO 1/3m':>9s} {'ISO 1/3x':>9s} | {'E2E SNR':>8s} {'E2E 1/3m':>9s} {'E2E 1/3x':>9s}")
            print("  " + "-" * 78)
            for sname, _ in stages:
                im = iso_m[sname]
                em = e2e_m[sname]
                print(f"  {sname:18s} | {im['snr_dB']:+7.2f}  {im['oct3_mean_dB']:8.4f}  {im['oct3_max_dB']:8.4f} | {em['snr_dB']:+7.2f}  {em['oct3_mean_dB']:8.4f}  {em['oct3_max_dB']:8.4f}")

    # Compute mean across all 6 (clip x volume) held-out runs per stage
    print("\n================ AGGREGATE ACROSS 6 HELD-OUT RUNS (3 clips x 2 vols) ================")
    agg = {}
    for sname, _ in stages:
        i_snrs = [all_res["stage_isolated"][k][sname]["snr_dB"] for k in all_res["stage_isolated"]]
        i_mean = [all_res["stage_isolated"][k][sname]["oct3_mean_dB"] for k in all_res["stage_isolated"]]
        i_max = [all_res["stage_isolated"][k][sname]["oct3_max_dB"] for k in all_res["stage_isolated"]]
        e_snrs = [all_res["end_to_end"][k][sname]["snr_dB"] for k in all_res["end_to_end"]]
        e_mean = [all_res["end_to_end"][k][sname]["oct3_mean_dB"] for k in all_res["end_to_end"]]
        e_max = [all_res["end_to_end"][k][sname]["oct3_max_dB"] for k in all_res["end_to_end"]]
        agg[sname] = {
            "iso_mean_snr_dB": round(float(np.mean(i_snrs)), 2),
            "iso_mean_oct3_dB": round(float(np.mean(i_mean)), 4),
            "iso_worst_oct3_dB": round(float(np.max(i_max)), 4),
            "e2e_mean_snr_dB": round(float(np.mean(e_snrs)), 2),
            "e2e_mean_oct3_dB": round(float(np.mean(e_mean)), 4),
            "e2e_worst_oct3_dB": round(float(np.max(e_max)), 4),
        }
        a = agg[sname]
        print(f"  {sname:18s} | ISO SNR={a['iso_mean_snr_dB']:+6.2f} dB  1/3-oct mean={a['iso_mean_oct3_dB']:.4f} dB (worst={a['iso_worst_oct3_dB']:.4f}) | E2E 1/3-oct mean={a['e2e_mean_oct3_dB']:.4f} dB (worst={a['e2e_worst_oct3_dB']:.4f})")

    all_res["aggregate"] = agg
    with open(os.path.join(RES, "reconstruct_benchmark.json"), "w") as f:
        json.dump(all_res, f, indent=2)
    print("\nSaved results/reconstruct_benchmark.json")


if __name__ == "__main__":
    main()
