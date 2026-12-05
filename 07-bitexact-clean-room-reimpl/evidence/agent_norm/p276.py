"""p276: Fix dlopen cache for tau(R) sweep + inspect B3 rise-unlock freeze & k=0..40 startup."""
import array
import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
SRC_C = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

def make_sine_seg(segs: list[tuple[int, float]]) -> array.array:
    tot = sum(n for n, _ in segs)
    x = array.array("f", [0.0] * (2 * tot))
    idx = 0
    for n, db in segs:
        amp = 10.0 ** (db / 20.0) if db > -200 else 0.0
        for _ in range(n):
            s = math.sin(2.0 * math.pi * 1000.0 * idx / SR) * amp
            x[2 * idx] = s
            x[2 * idx + 1] = s
            idx += 1
    return x

x_sd = make_sine_seg([(120 * 4096, -14.0), (120 * 4096, -34.0)])
x_rg = make_sine_seg([(47 * 4096, -14.0), (94 * 4096, -54.0)])
x_3l = make_sine_seg([(96 * 4096, -14.0), (48 * 4096, -20.0), (96 * 4096, -30.0)])
x_up = make_sine_seg([(120 * 4096, -28.0), (120 * 4096, -22.0)])

ref_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
ref_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
ref_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
ref_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
clip_data = []
for clip in clips:
    cap_dir = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    clip_data.append((clip, oracle.read_f32(cap_dir / "00_in.f32"), oracle.read_f32(cap_dir / "01_Norm.f32")))

OLD_TAU = """        double tau = 5.0;
        if (Wgt > 1e-12) {
            double R = Wlt / Wgt;
            if (R >= 3.18) {
                tau = 2.0;
            } else if (R > 1.27) {
                tau = 5.0 - 3.0 * (R - 1.27) / (3.18 - 1.27);
            }
        }"""

OLD_WINIT = "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 0.960 / dt4k; /* W_init = 0.960 s / (4096/sr) = 11.25 */"

variants = [
    ("baseline (R lin [1.27,3.18], W=0.960/dt)", OLD_TAU, OLD_WINIT),
    ("R_dB lin [1.0,5.0] dB", """        double tau = 5.0;
        if (Wgt > 1e-12 && Wlt > 1e-12) {
            double rdb = 10.0 * log10(Wlt / Wgt);
            if (rdb >= 5.0) tau = 2.0;
            else if (rdb > 1.0) tau = 5.0 - 3.0 * (rdb - 1.0) / 4.0;
        }""", OLD_WINIT),
    ("R_dB geom 5*(2/5)^u [1,5] dB", """        double tau = 5.0;
        if (Wgt > 1e-12 && Wlt > 1e-12) {
            double rdb = 10.0 * log10(Wlt / Wgt);
            if (rdb >= 5.0) tau = 2.0;
            else if (rdb > 1.0) tau = 5.0 * pow(2.0 / 5.0, (rdb - 1.0) / 4.0);
        }""", OLD_WINIT),
    ("R_dB harm 1/tau [1,5] dB", """        double tau = 5.0;
        if (Wgt > 1e-12 && Wlt > 1e-12) {
            double rdb = 10.0 * log10(Wlt / Wgt);
            if (rdb >= 5.0) tau = 2.0;
            else if (rdb > 1.0) {
                double u = (rdb - 1.0) / 4.0;
                tau = 1.0 / ((1.0 - u) / 5.0 + u / 2.0);
            }
        }""", OLD_WINIT),
    ("R_dB lin [1.0,5.0] dB, W=1.0/dt*exp(-dt/2)", """        double tau = 5.0;
        if (Wgt > 1e-12 && Wlt > 1e-12) {
            double rdb = 10.0 * log10(Wlt / Wgt);
            if (rdb >= 5.0) tau = 2.0;
            else if (rdb > 1.0) tau = 5.0 - 3.0 * (rdb - 1.0) / 4.0;
        }""", "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = (1.0 / dt4k) * exp(-dt4k / 2.0);"),
    ("R_dB lin [0.5,5.0] dB", """        double tau = 5.0;
        if (Wgt > 1e-12 && Wlt > 1e-12) {
            double rdb = 10.0 * log10(Wlt / Wgt);
            if (rdb >= 5.0) tau = 2.0;
            else if (rdb > 0.5) tau = 5.0 - 3.0 * (rdb - 0.5) / 4.5;
        }""", OLD_WINIT),
    ("R_dB lin [1.0,4.5] dB", """        double tau = 5.0;
        if (Wgt > 1e-12 && Wlt > 1e-12) {
            double rdb = 10.0 * log10(Wlt / Wgt);
            if (rdb >= 4.5) tau = 2.0;
            else if (rdb > 1.0) tau = 5.0 - 3.0 * (rdb - 1.0) / 3.5;
        }""", OLD_WINIT),
    ("R lin [1.2589, 3.1623] (10^0.1..10^0.5)", """        double tau = 5.0;
        if (Wgt > 1e-12) {
            double R = Wlt / Wgt;
            const double R0 = 1.2589254117941673, R1 = 3.1622776601683795;
            if (R >= R1) tau = 2.0;
            else if (R > R0) tau = 5.0 - 3.0 * (R - R0) / (R1 - R0);
        }""", OLD_WINIT),
    ("R harm 1/tau [1.2589, 3.1623]", """        double tau = 5.0;
        if (Wgt > 1e-12) {
            double R = Wlt / Wgt;
            const double R0 = 1.2589254117941673, R1 = 3.1622776601683795;
            if (R >= R1) tau = 2.0;
            else if (R > R0) {
                double u = (R - R0) / (R1 - R0);
                tau = 1.0 / ((1.0 - u) / 5.0 + u / 2.0);
            }
        }""", OLD_WINIT),
    ("R geom [1.2589, 3.1623]", """        double tau = 5.0;
        if (Wgt > 1e-12) {
            double R = Wlt / Wgt;
            const double R0 = 1.2589254117941673, R1 = 3.1622776601683795;
            if (R >= R1) tau = 2.0;
            else if (R > R0) {
                double u = (R - R0) / (R1 - R0);
                tau = 5.0 * pow(2.0 / 5.0, u);
            }
        }""", OLD_WINIT),
    ("CDF = Wlt/(Wlt+Wgt) lin [0.55, 0.76]", """        double tau = 5.0;
        if (Wgt > 1e-12) {
            double cdf = Wlt / (Wlt + Wgt);
            if (cdf >= 0.76) tau = 2.0;
            else if (cdf > 0.55) tau = 5.0 - 3.0 * (cdf - 0.55) / (0.76 - 0.55);
        }""", OLD_WINIT),
    ("CDF = Wlt/(Wlt+Wgt) lin [5/9, 3/4]", """        double tau = 5.0;
        if (Wgt > 1e-12) {
            double cdf = Wlt / (Wlt + Wgt);
            const double c0 = 5.0/9.0, c1 = 0.75;
            if (cdf >= c1) tau = 2.0;
            else if (cdf > c0) tau = 5.0 - 3.0 * (cdf - c0) / (c1 - c0);
        }""", OLD_WINIT),
    ("R lin [1.27,3.18], W=1.0/dt (11.71875)", OLD_TAU, "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 1.0 / dt4k;"),
    ("R lin [1.27,3.18], W=12.0", OLD_TAU, "st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 12.0;"),
]

print("=== TAU(R) & W_INIT SWEEP (unique dylibs) ===")
for idx, (tag, tau_code, winit_code) in enumerate(variants):
    code = SRC_C.replace(OLD_TAU, tau_code).replace(OLD_WINIT, winit_code)
    cpath = SCRATCH / f"tmp_276_{idx}.c"
    dpath = SCRATCH / f"tmp_276_{idx}.dylib"
    cpath.write_text(code)
    subprocess.run(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", str(cpath), "-o", str(dpath)], check=True)
    lib = ctypes.CDLL(str(dpath))
    lib.norm_create.restype = ctypes.c_void_p
    lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, ctypes.c_int]
    lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.norm_destroy.argtypes = [ctypes.c_void_p]

    def run_one(xin, p28=-18.0, bs=512):
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
        out = array.array("f", [0.0] * len(xin))
        lib.norm_process_interleaved(st, xin.buffer_info()[0], out.buffer_info()[0], len(xin)//2, bs)
        lib.norm_destroy(st)
        return out

    s_sd = oracle.compare_f32(ref_sd, run_one(x_sd, -18.0))["snr_db"]
    s_rg = oracle.compare_f32(ref_rg, run_one(x_rg, -18.0))["snr_db"]
    s_3l = oracle.compare_f32(ref_3l, run_one(x_3l, -14.0))["snr_db"]
    s_up = oracle.compare_f32(ref_up, run_one(x_up, -28.0))["snr_db"]
    snrs = [oracle.compare_f32(ref, run_one(xin, -18.0))["snr_db"] for _, xin, ref in clip_data]
    print(f"  {tag:42s} | sd={s_sd:6.2f} rg={s_rg:6.2f} 3l={s_3l:6.2f} up={s_up:6.2f} | 5trk={sum(snrs)/5:6.2f} ({', '.join(f'{v:.1f}' for v in snrs)})")
    os.remove(cpath)
    os.remove(dpath)
