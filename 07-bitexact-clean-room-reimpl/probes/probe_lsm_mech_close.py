"""Diagnostic & closing probe for Stage 10b LSM Case A (Mechanical: Vel + Disp + SamplePeak)."""

from __future__ import annotations

import array
import ctypes
import math
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import oracle
from mac_primitives import as_f32_ptr
from stages.stage10b_lsm_pdef import Stage10bLSMPdef, _LsmPdefConfigC

PROBES_DIR = Path(__file__).resolve().parent
C_SRC = PROBES_DIR / "probe_lsm_mech_close.c"
DYLIB = PROBES_DIR / "libprobe_lsm_mech_close.dylib"

OV_CASE_A = [
    ("LSM", 1048580, 1.0),  # ControlSamplePeak
    ("LSM", 1048581, 0.0),  # ControlDisplacement
    ("LSM", 1048582, 1.0),  # ControlVelocity
    ("LSM", 1048583, 0.0),  # ControlPower
    ("LSM", 1048584, 0.0),  # ControlTemperature
]
OV_VEL_ONLY = [
    ("LSM", 1048580, 0.0),
    ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 1.0),
    ("LSM", 1048583, 0.0),
    ("LSM", 1048584, 0.0),
]
OV_PK_ONLY = [
    ("LSM", 1048580, 1.0),
    ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0),
    ("LSM", 1048584, 0.0),
]
OV_DISP_ONLY = [
    ("LSM", 1048580, 0.0),
    ("LSM", 1048581, 1.0),
    ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0),
    ("LSM", 1048584, 0.0),
]


def load_proto_lib():
    if not DYLIB.exists() or C_SRC.stat().st_mtime > DYLIB.stat().st_mtime:
        subprocess.run(
            [
                "clang", "-O2", "-fPIC", "-shared",
                str(C_SRC), "-framework", "Accelerate", "-lm",
                "-o", str(DYLIB),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(DYLIB))
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    lib.lsm_pdef_create.argtypes = [ctypes.POINTER(_LsmPdefConfigC)]
    lib.lsm_pdef_create.restype = ctypes.c_void_p
    lib.lsm_pdef_reset.argtypes = [ctypes.c_void_p]
    lib.lsm_pdef_reset.restype = None
    lib.lsm_pdef_destroy.argtypes = [ctypes.c_void_p]
    lib.lsm_pdef_destroy.restype = None
    lib.lsm_pdef_process_interleaved.argtypes = [
        ctypes.c_void_p, c_f32_p, ctypes.c_int, c_f32_p, ctypes.c_size_t, ctypes.c_size_t,
    ]
    lib.lsm_pdef_process_interleaved.restype = None
    lib.lsm_pdef_set_trace.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_f32_p,
    ]
    lib.lsm_pdef_set_trace.restype = None
    return lib


def run_proto(
    params: dict,
    x: array.array,
    overrides=None,
    block_size: int = 512,
    trace_ch: int = -1,
    trace_blk0: int = -1,
    trace_blk1: int = -1,
    exp_flags: int = 0,
    dump_bands: bool = False,
):
    lib = load_proto_lib()
    st_ref = Stage10bLSMPdef.from_lsm_params(params, overrides=overrides)
    cfg = st_ref.cfg_c
    state = lib.lsm_pdef_create(ctypes.byref(cfg))
    n_frames = len(x) // 4
    band_buf = array.array("f", [0.0]) * (n_frames * 5) if dump_bands else None
    band_ptr = as_f32_ptr(band_buf) if band_buf is not None else ctypes.POINTER(ctypes.c_float)()
    lib.lsm_pdef_set_trace(state, trace_ch, trace_blk0, trace_blk1, exp_flags, band_ptr)
    out4 = array.array("f", [0.0]) * (n_frames * 4)
    lib.lsm_pdef_process_interleaved(state, as_f32_ptr(x), 4, as_f32_ptr(out4), n_frames, block_size)
    lib.lsm_pdef_destroy(state)
    return out4, band_buf


def zero_tweeters(buf4: array.array) -> array.array:
    out = array.array("f", buf4)
    out[2::4] = array.array("f", [0.0]) * (len(buf4) // 4)
    out[3::4] = array.array("f", [0.0]) * (len(buf4) // 4)
    return out


def solve_5x5_ls(A_rows, y_vec, ridge=1e-12):
    # Solve (A^T A + ridge I) g = A^T y via Gaussian elimination
    M = [[0.0] * 6 for _ in range(5)]
    for i in range(5):
        M[i][i] = ridge
    for row, yv in zip(A_rows, y_vec):
        for i in range(5):
            M[i][5] += row[i] * yv
            for j in range(5):
                M[i][j] += row[i] * row[j]
    # Gaussian elimination with partial pivoting
    for i in range(5):
        piv = max(range(i, 5), key=lambda r: abs(M[r][i]))
        M[i], M[piv] = M[piv], M[i]
        if abs(M[i][i]) < 1e-20:
            continue
        for r in range(i + 1, 5):
            fac = M[r][i] / M[i][i]
            for c in range(i, 6):
                M[r][c] -= fac * M[i][c]
    g = [0.0] * 5
    for i in range(4, -1, -1):
        if abs(M[i][i]) < 1e-20:
            g[i] = 1.0
        else:
            g[i] = (M[i][5] - sum(M[i][c] * g[c] for c in range(i + 1, 5))) / M[i][i]
    # Compute residual
    res2 = 0.0
    for row, yv in zip(A_rows, y_vec):
        pred = sum(row[b] * g[b] for b in range(5))
        res2 += (yv - pred) ** 2
    return g, math.sqrt(res2 / max(len(y_vec), 1))


def trace_case(cap: str, ch: int, blk0: int, blk1: int):
    print(f"\n================ TRACE {cap} ch{ch} blks {blk0}..{blk1} ================")
    params = oracle.get_box_params("AID37_general", "LSM")
    x = zero_tweeters(oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32"))
    ref = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512,
                         protection="default", pilot="off", overrides=OV_VEL_ONLY)
    pred, bands = run_proto(params, x, overrides=OV_VEL_ONLY,
                            trace_ch=ch, trace_blk0=blk0, trace_blk1=blk1, dump_bands=True)
    for blk in range(blk0, blk1 + 1):
        s0 = blk * 256
        # Fit oracle gains on hold region [160..255]
        A_rows = []
        y_orc = []
        y_prd = []
        band_rms = [0.0] * 5
        for k in range(160, 256):
            idx = s0 + k
            row = [bands[idx * 5 + b] for b in range(5)]
            for b in range(5):
                band_rms[b] += row[b] * row[b]
            A_rows.append(row)
            y_orc.append(ref[idx * 4 + ch])
            y_prd.append(pred[idx * 4 + ch])
        band_rms = [math.sqrt(v / 96.0) for v in band_rms]
        g_orc, r_orc = solve_5x5_ls(A_rows, y_orc, ridge=1e-13)
        g_prd, r_prd = solve_5x5_ls(A_rows, y_prd, ridge=1e-13)
        e_blk = math.sqrt(sum((ref[(s0 + k) * 4 + ch] - pred[(s0 + k) * 4 + ch]) ** 2 for k in range(256)) / 256.0)
        e_atk = math.sqrt(sum((ref[(s0 + k) * 4 + ch] - pred[(s0 + k) * 4 + ch]) ** 2 for k in range(160)) / 160.0)
        e_hld = math.sqrt(sum((ref[(s0 + k) * 4 + ch] - pred[(s0 + k) * 4 + ch]) ** 2 for k in range(160, 256)) / 96.0)
        print(f"  FIT blk={blk:4d} | rmse={e_blk:.2e} (atk={e_atk:.2e}, hld={e_hld:.2e}) | bRMS=[{band_rms[0]:.3f} {band_rms[1]:.3f} {band_rms[2]:.3f} {band_rms[3]:.3f} {band_rms[4]:.3f}]")
        print(f"    g_orc(hld)=[{g_orc[0]:.5f} {g_orc[1]:.5f} {g_orc[2]:.5f} {g_orc[3]:.5f} {g_orc[4]:.5f}] (res={r_orc:.2e})")
        print(f"    g_prd(hld)=[{g_prd[0]:.5f} {g_prd[1]:.5f} {g_prd[2]:.5f} {g_prd[3]:.5f} {g_prd[4]:.5f}] (res={r_prd:.2e})")


def compute_metrics(ref: array.array, pred: array.array, chs=(0, 1)):
    import struct
    s2 = 0.0
    e2 = 0.0
    ma = 0.0
    nd = 0
    max_u = 0
    n_tot = 0
    for i in range(0, len(ref), 4):
        for ch in chs:
            r = ref[i + ch]
            p = pred[i + ch]
            n_tot += 1
            s2 += r * r
            d = r - p
            e2 += d * d
            ad = abs(d)
            if ad > ma:
                ma = ad
            if r != p:
                nd += 1
                ur = struct.unpack("<I", struct.pack("<f", r))[0]
                up = struct.unpack("<I", struct.pack("<f", p))[0]
                ir = (ur ^ 0x80000000) if (ur & 0x80000000) == 0 else (~ur & 0xFFFFFFFF)
                ip = (up ^ 0x80000000) if (up & 0x80000000) == 0 else (~up & 0xFFFFFFFF)
                du = abs(ir - ip)
                if du > max_u:
                    max_u = du
    snr = 10.0 * math.log10(s2 / e2) if e2 > 0.0 else float("inf")
    return snr, ma, max_u, nd, n_tot


# Canonical Mechanical Case A flags:
#   bit 0 (1):        Pass-2 releasing-band threshold = 10^(-3/20) = 0.7079457843841379
#   bit 1 (2):        Exact 0-ULP float32 attack ramp fmaf(ramp_down_f32, gs-gt, gt),
#                     left-to-right non-FMA 5-band synthesis, 0.99f*(float)g_tgt, block-end f32 g_cur
#   bit 5 (32):       Unified Pass-1 + single shared Pass-2 across all enabled limiters
#   bit 6 (64):       Pass-2 KEEP_P1_REL merge guard
#   bit 8 (256):      Per-sample soft-knee v_lim_win / x_lim_win + 192-sample delay + falling linear ramp
#   bit 9 (512):      Active pre-trigger gate = 0.90 * limit
#   bit 10 (1024):    Sub-knee iter-0 threshold = 1.0 / 0.99 when max_v <= 0.95*v_raw or max_x <= 0.99*x_raw
#   bit 13 (8192):    Exact 0-ULP 64B-aligned 640-pt vDSP_DFT_zrop overlap-save 5-band filterbank
#                     (320-pt zrop INVERSE kernels centered at c_h=416, 4 inv DFTs + u4 = u_del - u0..u3)
#   bit 16 (65536):   Bypass deactivation threshold = 10^(-0.01/20) + g_cur snap to 1.0
#   bit 18 (262144):  Per-band release-to-unity snap at 10^(-0.01/20)
#   bit 19 (524288):  Displacement solver window start x_start = 0 (Velocity keeps v_start = 48)
#   bit 20 (1048576): Exact Disp -> Vel -> SamplePeak sequential cascade inside unified Pass-1 & Pass-2
#   bit 23 (8388608): Idle pre-trigger gate = 0.9790123 (Vel) / 0.9957819 (Disp)
#   bits 24..26 (6<<24): Float32-bilinear 3-tier vectorized TDF-II fmaf biquads (H_v & H_x)
#   bit 28 (1<<28):   SamplePeak Pass-2 unified with -3.0 dB + KEEP_P1_REL
#   bit 29 (1<<29):   Exact -0.01 dB = 0.9988493699365052 snap & deactivation threshold
CANONICAL_FLAGS = (
    1 | 2 | 32 | 64 | 256 | 512 | 1024 | 8192 | 65536 | 262144 | 524288 | 1048576 | 8388608 | (6 << 24) | (1 << 28) | (1 << 29)
)


def run_verification_suite():
    params = oracle.get_box_params("AID37_general", "LSM")
    st_ref = Stage10bLSMPdef.from_lsm_params(params)
    c0 = st_ref.cfg_c.ch[0]
    fs = 48000.0

    print("========================================================================================")
    print("  STAGE 10b_LSM_Pdef CASE A (MECHANICAL) — BEFORE vs AFTER VERIFICATION SUITE")
    print("========================================================================================")

    # 1) Quiet 0-ULP preservation check (stepped_pink_v100_Pdef full 4-ch)
    x_sp4 = oracle.read_f32(oracle.CAPTURES_DIR / "stepped_pink_v100_Pdef" / "09_ControlFreak.f32")
    r_sp4 = oracle.run_box("LSM", x_sp4, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off")
    p_sp4_base, _ = run_proto(params, x_sp4, exp_flags=0)
    p_sp4_new, _ = run_proto(params, x_sp4, exp_flags=CANONICAL_FLAGS)
    m_b = compute_metrics(r_sp4, p_sp4_base, chs=(0, 1, 2, 3))
    m_n = compute_metrics(r_sp4, p_sp4_new, chs=(0, 1, 2, 3))
    print(f"\n[QUIET 0-ULP CHECK] stepped_pink_v100_Pdef (all 4 ch, full Pdef):")
    print(f"  Baseline : ndiff={m_b[3]:7d}/{m_b[4]}  max_abs={m_b[1]:.2e}  max_ulp={m_b[2]}")
    print(f"  Canonical: ndiff={m_n[3]:7d}/{m_n[4]}  max_abs={m_n[1]:.2e}  max_ulp={m_n[2]}")

    # 2) All 4 Case A real tracks (zero tweeters, ControlTemperature=0)
    print("\n[REAL TRACKS — Case A: Vel + SamplePeak, zero tweeters, ControlTemperature=0]")
    print(f"{'Track':25s} | {'Base SNR (ch0/ch1)':>22s} | {'New SNR (ch0/ch1)':>22s} {'NewMax':>9s} {'ndiff/tot':>15s} {'maxULP':>10s} | {'Gain':>7s}")
    print("-" * 124)
    for cap in [
        "system_sounds_v100_Pdef",
        "speech_v100_Pdef",
        "music_synth_v100_Pdef",
        "sweep_m6_v100_Pdef",
    ]:
        x = zero_tweeters(oracle.read_f32(oracle.CAPTURES_DIR / cap / "09_ControlFreak.f32"))
        ref = oracle.run_box(
            "LSM", x, in_ch=4, mvsc=1.0, block_size=512,
            protection="default", pilot="off", overrides=OV_CASE_A,
        )
        pb, _ = run_proto(params, x, overrides=OV_CASE_A, exp_flags=0)
        pn, _ = run_proto(params, x, overrides=OV_CASE_A, exp_flags=CANONICAL_FLAGS)
        sb = compute_metrics(ref, pb, (0, 1))
        sb0 = compute_metrics(ref, pb, (0,))[0]
        sb1 = compute_metrics(ref, pb, (1,))[0]
        sn = compute_metrics(ref, pn, (0, 1))
        sn0 = compute_metrics(ref, pn, (0,))[0]
        sn1 = compute_metrics(ref, pn, (1,))[0]
        print(
            f"{cap:25s} | {sb[0]:6.2f} ({sb0:5.1f}/{sb1:5.1f}) | "
            f"{sn[0]:6.2f} ({sn0:5.1f}/{sn1:5.1f}) {sn[1]:9.2e} {sn[3]:7d}/{sn[4]:<7d} {sn[2]:10d} | {sn[0]-sb[0]:+6.2f}dB"
        )

    # Also stepped_pink Case A with zero tweeters (exercises soft velocity onset at blk>=754)
    x_sp0 = zero_tweeters(x_sp4)
    r_sp0 = oracle.run_box("LSM", x_sp0, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=OV_CASE_A)
    pb_sp0, _ = run_proto(params, x_sp0, overrides=OV_CASE_A, exp_flags=0)
    pn_sp0, _ = run_proto(params, x_sp0, overrides=OV_CASE_A, exp_flags=CANONICAL_FLAGS)
    sb = compute_metrics(r_sp0, pb_sp0, (0, 1))
    sn = compute_metrics(r_sp0, pn_sp0, (0, 1))
    print(f"{'stepped_pink (zero tw)':25s} | {sb[0]:6.2f} {'':15s} | {sn[0]:6.2f} {'':15s} {sn[1]:9.2e} {sn[3]:7d}/{sn[4]:<7d} {sn[2]:10d} | {sn[0]-sb[0]:+6.2f}dB")

    # 3) Synthetic PeakOnly, VelOnly, DispOnly tests
    rdc, bl, mms, rms, kms, vfs = (
        c0.rdc_ohms, c0.bl_tm, c0.mms_grams * 1e-3, c0.rms_kg_s, c0.kms_n_m, c0.volts_full_scale,
    )
    def hv_mag(f):
        w = 2.0 * math.pi * f
        return abs((bl / (rdc * mms)) * (1j * w) / ((kms / mms - w * w) + 1j * w * (rms + bl * bl / rdc) / mms)) * vfs
    def hx_mag(f):
        w = 2.0 * math.pi * f
        return abs((bl / (rdc * mms)) / ((kms / mms - w * w) + 1j * w * (rms + bl * bl / rdc) / mms)) * vfs

    ov_pk_nc = OV_PK_ONLY + [("LSM", 1048587, 0.0)]
    ov_vel_nc = OV_VEL_ONLY + [("LSM", 1048587, 0.0)]
    ov_dsp_nc = OV_DISP_ONLY + [("LSM", 1048587, 0.0)]

    # PeakOnly impulse 1.5
    ximp_p = array.array("f", [0.0]) * (8192 * 4)
    ximp_p[1000 * 4] = 1.5
    # PeakOnly boosted real music_synth * 3 (2s)
    xm = zero_tweeters(oracle.read_f32(oracle.CAPTURES_DIR / "music_synth_v100_Pdef" / "09_ControlFreak.f32"))[: 48000 * 2 * 4]
    xm_pk3 = array.array("f", [v * 3.0 for v in xm])
    # VelOnly saturated 521 Hz & 900 Hz
    x521 = array.array("f", [0.0]) * (24576 * 4)
    for i in range(24576):
        x521[i * 4] = 0.50 * math.sin(2.0 * math.pi * 521.0 * i / fs)
    x900 = array.array("f", [0.0]) * (12288 * 4)
    for i in range(12288):
        x900[i * 4] = 0.50 * math.sin(2.0 * math.pi * 900.0 * i / fs)
    # VelOnly 600 Hz step 1.5 -> 0.9
    amp600 = c0.velocity_limit[0] / hv_mag(600.0)
    x600_st = array.array("f", [0.0]) * (20 * 256 * 4)
    for i in range(20 * 256):
        a = (1.50 if i < 10 * 256 else 0.90) * amp600
        x600_st[i * 4] = a * math.sin(2.0 * math.pi * 600.0 * i / fs)
    # VelOnly impulse 10.0
    ximp_v = array.array("f", [0.0]) * (8192 * 4)
    ximp_v[1000 * 4] = 10.0
    # DispOnly tests
    amp150 = c0.displacement_limit / hx_mag(150.0)
    amp400 = c0.displacement_limit / hx_mag(400.0)
    xd_hann = array.array("f", [0.0]) * (40 * 256 * 4)
    for i in range(1024, 1024 + 4096):
        w = 0.5 * (1.0 - math.cos(2.0 * math.pi * (i - 1024) / 4096.0))
        xd_hann[i * 4] = w * 1.5 * amp150 * math.sin(2.0 * math.pi * 150.0 * i / fs)
    xd_step = array.array("f", [0.0]) * (40 * 256 * 4)
    for i in range(40 * 256):
        a = (1.5 if i < 12 * 256 else 1.0) * amp150
        xd_step[i * 4] = a * math.sin(2.0 * math.pi * 150.0 * i / fs)
    xd_2tone = array.array("f", [0.0]) * (40 * 256 * 4)
    for i in range(40 * 256):
        a1 = (1.2 if i < 10 * 256 else 0.5) * amp150
        a2 = (0.4 if i < 10 * 256 else 1.1) * amp400
        xd_2tone[i * 4] = a1 * math.sin(2.0 * math.pi * 150.0 * i / fs) + a2 * math.sin(2.0 * math.pi * 400.0 * i / fs)
    ov_dsp_ms = OV_DISP_ONLY + [("LSM", 1034 * 1024 + 2, 0.0001), ("LSM", 1035 * 1024 + 2, 0.0001)]
    ov_vd_ms = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 1.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
        ("LSM", 1034 * 1024 + 2, 0.0001), ("LSM", 1035 * 1024 + 2, 0.0001),
    ]
    ov_vd_nc = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 1.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0),
        ("LSM", 1048587, 0.0), ("LSM", 1034 * 1024 + 2, 0.0001),
    ]
    # Vel+Disp 2-tone (150 + 900 Hz) and (150 + 350 Hz)
    x_vd900 = array.array("f", [0.0]) * (20 * 256 * 4)
    a150_vd = 1.6 * 0.0001 / hx_mag(150.0)
    a900_vd = 1.6 * c0.velocity_limit[0] / hv_mag(900.0)
    for i in range(20 * 256):
        v = a900_vd * math.sin(2.0 * math.pi * 900.0 * i / fs)
        if i >= 8 * 256:
            v += a150_vd * math.sin(2.0 * math.pi * 150.0 * i / fs)
        x_vd900[i * 4] = v
    x_vd350 = array.array("f", [0.0]) * (20 * 256 * 4)
    a350_vd = 1.6 * c0.velocity_limit[0] / hv_mag(350.0)
    a150_vd2 = 1.8 * 0.0001 / hx_mag(150.0)
    for i in range(20 * 256):
        v = a350_vd * math.sin(2.0 * math.pi * 350.0 * i / fs)
        if i >= 8 * 256:
            v += a150_vd2 * math.sin(2.0 * math.pi * 150.0 * i / fs)
        x_vd350[i * 4] = v
    # Vel+Peak 2-tone (521 + 4000 Hz)
    x_vp = array.array("f", [0.0]) * (16 * 256 * 4)
    for i in range(16 * 256):
        x_vp[i * 4] = 0.40 * math.sin(2.0 * math.pi * 521.0 * i / fs) + 0.80 * math.sin(2.0 * math.pi * 4000.0 * i / fs)
    ov_vp_nc = OV_CASE_A + [("LSM", 1048587, 0.0)]

    synth_tests = [
        ("PeakOnly impulse 1.5", ximp_p, ov_pk_nc, (0,)),
        ("PeakOnly music_synth*3", xm_pk3, OV_PK_ONLY, (0, 1)),
        ("VelOnly impulse 10.0", ximp_v, ov_vel_nc, (0,)),
        ("VelOnly sat 521 Hz", x521, ov_vel_nc, (0,)),
        ("VelOnly sat 900 Hz", x900, ov_vel_nc, (0,)),
        ("VelOnly 600Hz 1.5->0.9", x600_st, ov_vel_nc, (0,)),
        ("DispOnly 150Hz Hann 1.5x", xd_hann, ov_dsp_nc, (0,)),
        ("DispOnly 150Hz 1.5->1.0", xd_step, ov_dsp_nc, (0,)),
        ("DispOnly 2-tone 150+400", xd_2tone, ov_dsp_nc, (0,)),
        ("DispOnly music (0.1mm)", xm, ov_dsp_ms, (0, 1)),
        ("Vel+Disp+Pk music(0.1mm)", xm, ov_vd_ms, (0, 1)),
        ("Vel+Disp 150+900Hz", x_vd900, ov_vd_nc, (0,)),
        ("Vel+Disp 150+350Hz", x_vd350, ov_vd_nc, (0,)),
        ("Vel+Peak 521+4000Hz", x_vp, ov_vp_nc, (0,)),
    ]

    print("\n[SYNTHETIC & ISOLATED / MULTI-LIMITER BENCHMARKS]")
    print(f"{'Test':25s} | {'Base SNR':>9s} {'BaseMax':>9s} | {'New SNR':>9s} {'NewMax':>9s} {'ndiff/tot':>15s} {'maxULP':>10s} | {'Gain':>8s}")
    print("-" * 112)
    for label, x, ov, chs in synth_tests:
        ref = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov)
        pb, _ = run_proto(params, x, overrides=ov, exp_flags=0)
        pn, _ = run_proto(params, x, overrides=ov, exp_flags=CANONICAL_FLAGS)
        sb = compute_metrics(ref, pb, chs)
        sn = compute_metrics(ref, pn, chs)
        print(
            f"{label:25s} | {sb[0]:7.2f}dB {sb[1]:9.2e} | {sn[0]:7.2f}dB {sn[1]:9.2e} {sn[3]:7d}/{sn[4]:<7d} {sn[2]:10d} | {sn[0]-sb[0]:+7.2f}dB"
        )


if __name__ == "__main__":
    run_verification_suite()
