"""p295: 100-dB microscope on x240 + 3l + sd + rg + up + 5trk to nail the EXACT analytical tau(R) formula!"""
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

def make_sine_seg(segs):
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
x_240 = make_sine_seg([(240 * 4096, -14.0), (120 * 4096, -24.0)])
x_240_6 = make_sine_seg([(240 * 4096, -14.0), (120 * 4096, -20.0)])

ref_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
ref_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
ref_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
ref_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
ref_240 = oracle.run_box("Norm", x_240, 2, block_size=512, overrides=[("Norm", 28, -14.0)])
ref_240_6 = oracle.run_box("Norm", x_240_6, 2, block_size=512, overrides=[("Norm", 28, -14.0)])

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
clip_data = []
for clip in clips:
    cd = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    clip_data.append((clip, oracle.read_f32(cd / "00_in.f32"), oracle.read_f32(cd / "01_Norm.f32")))

OLD_PGATE = """    /* 1.000 s relative-gate reference LPF directly on delayed p_m (initialized at 0.0) */
    st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;"""
GATED_PGATE = """    if (st->det3_k >= 4 && L_m > -70.0) {
        st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    }
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;"""

OLD_TAU = """        double tau = 5.0;
        if (Wgt > 1e-12) {
            double R = Wlt / Wgt;
            if (R >= 3.18) {
                tau = 2.0;
            } else if (R > 1.27) {
                tau = 5.0 - 3.0 * (R - 1.27) / (3.18 - 1.27);
            }
        }"""

base = SRC_C.replace(OLD_PGATE, GATED_PGATE)

def make_tau_lin(r0, r1):
    return f"""        double tau = 5.0;
        if (Wgt <= 1e-12) {{ tau = (Wlt > 1e-12) ? 2.0 : 5.0; }}
        else {{
            double R = Wlt / Wgt;
            if (R >= {r1}) tau = 2.0;
            else if (R > {r0}) tau = 5.0 - 3.0 * (R - {r0}) / ({r1} - {r0});
        }}"""

def make_tau_smoothstep(r0, r1):
    return f"""        double tau = 5.0;
        if (Wgt <= 1e-12) {{ tau = (Wlt > 1e-12) ? 2.0 : 5.0; }}
        else {{
            double R = Wlt / Wgt;
            if (R >= {r1}) tau = 2.0;
            else if (R > {r0}) {{
                double u = (R - {r0}) / ({r1} - {r0});
                tau = 5.0 - 3.0 * (u * u * (3.0 - 2.0 * u));
            }}
        }}"""

def make_tau_cos(r0, r1):
    return f"""        double tau = 5.0;
        if (Wgt <= 1e-12) {{ tau = (Wlt > 1e-12) ? 2.0 : 5.0; }}
        else {{
            double R = Wlt / Wgt;
            if (R >= {r1}) tau = 2.0;
            else if (R > {r0}) {{
                double u = (R - {r0}) / ({r1} - {r0});
                tau = 5.0 - 3.0 * 0.5 * (1.0 - cos(M_PI * u));
            }}
        }}"""

def make_tau_cdf_cos(c0, c1):
    return f"""        double tau = 5.0;
        if (Wlt + Wgt > 1e-12) {{
            double cdf = Wlt / (Wlt + Wgt);
            if (cdf >= {c1}) tau = 2.0;
            else if (cdf > {c0}) {{
                double u = (cdf - {c0}) / ({c1} - {c0});
                tau = 5.0 - 3.0 * 0.5 * (1.0 - cos(M_PI * u));
            }}
        }}"""

def make_tau_cdf_sstep(c0, c1):
    return f"""        double tau = 5.0;
        if (Wlt + Wgt > 1e-12) {{
            double cdf = Wlt / (Wlt + Wgt);
            if (cdf >= {c1}) tau = 2.0;
            else if (cdf > {c0}) {{
                double u = (cdf - {c0}) / ({c1} - {c0});
                tau = 5.0 - 3.0 * (u * u * (3.0 - 2.0 * u));
            }}
        }}"""

variants = [
    ("R lin [1.28, 3.16]", make_tau_lin(1.28, 3.16)),
    ("R lin [1.30, 3.15]", make_tau_lin(1.30, 3.15)),
    ("R lin [1.30, 3.18]", make_tau_lin(1.30, 3.18)),
    ("R lin [1.32, 3.15]", make_tau_lin(1.32, 3.15)),
    ("R lin [1.3333, 3.15]", make_tau_lin(4.0/3.0, 3.15)),
    ("R lin [1.3333, 3.1623]", make_tau_lin(4.0/3.0, math.sqrt(10.0))),
    ("R lin [1.35, 3.12]", make_tau_lin(1.35, 3.12)),
    ("R lin [1.35, 3.15]", make_tau_lin(1.35, 3.15)),
    ("R lin [1.35, 3.18]", make_tau_lin(1.35, 3.18)),
    ("R lin [1.40, 3.10]", make_tau_lin(1.40, 3.10)),
    ("R lin [1.40, 3.15]", make_tau_lin(1.40, 3.15)),
    ("R lin [1.25, 3.125] (5/4..25/8)", make_tau_lin(1.25, 3.125)),
    ("R smoothstep [1.0, 3.5]", make_tau_smoothstep(1.0, 3.5)),
    ("R cos [1.0, 3.5]", make_tau_cos(1.0, 3.5)),
    ("cdf cos [0.50, 0.78]", make_tau_cdf_cos(0.50, 0.78)),
    ("cdf smoothstep [0.50, 0.78]", make_tau_cdf_sstep(0.50, 0.78)),
    ("cdf cos [0.50, 0.80]", make_tau_cdf_cos(0.50, 0.80)),
]

print("=== FINE TAU(R) MICROSCOPE ===")
for idx, (tag, tc) in enumerate(variants):
    code = base.replace(OLD_TAU, tc)
    cpath = SCRATCH / f"tmp_295_{idx}.c"
    dpath = SCRATCH / f"tmp_295_{idx}.dylib"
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
    def run_one(xin, p28=-18.0):
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
        out = array.array("f", [0.0] * len(xin))
        lib.norm_process_interleaved(st, xin.buffer_info()[0], out.buffer_info()[0], len(xin)//2, 512)
        lib.norm_destroy(st)
        return out
    s_sd = oracle.compare_f32(ref_sd, run_one(x_sd, -18.0))["snr_db"]
    s_rg = oracle.compare_f32(ref_rg, run_one(x_rg, -18.0))["snr_db"]
    s_3l = oracle.compare_f32(ref_3l, run_one(x_3l, -14.0))["snr_db"]
    s_240 = oracle.compare_f32(ref_240, run_one(x_240, -14.0))["snr_db"]
    s_240_6 = oracle.compare_f32(ref_240_6, run_one(x_240_6, -14.0))["snr_db"]
    snrs = [oracle.compare_f32(ref, run_one(xin, -18.0))["snr_db"] for _, xin, ref in clip_data]
    print(f"  {tag:32s} | sd={s_sd:5.2f} rg={s_rg:5.2f} 3l={s_3l:5.2f} x240={s_240:6.2f} x6={s_240_6:6.2f} | 5trk={sum(snrs)/5:5.2f} ({', '.join(f'{v:.1f}' for v in snrs)})")
    os.remove(cpath)
    os.remove(dpath)
