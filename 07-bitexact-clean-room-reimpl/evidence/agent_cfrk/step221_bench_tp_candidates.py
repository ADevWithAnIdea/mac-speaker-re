import array, ctypes, math, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

# Compare Candidate A (P18_old + P38_ols, P=12), Candidate B (P18_old + P38_ols, P=16 lz=4),
# and Candidate C (P18_ols + P38_ols, P=16 lz=4) across ALL 5 real tracks + LOUD multi-tone!
tracks = [
    "system_sounds_v100_Poff",
    "stepped_pink_v100_Pdef",
    "music_synth_v100_Poff",
    "speech_v100_Poff",
    "step_transients_v100_Poff",
]

# Preload LF inputs and ground-truth 09_ControlFreak.f32 outputs!
data = {}
for t in tracks:
    d = oracle.CAPTURES_DIR / t
    x4 = oracle.deinterleave(oracle.read_f32(d / "08_Tone3.f32"), 4)
    y4 = oracle.deinterleave(oracle.read_f32(d / "09_ControlFreak.f32"), 4)
    data[t] = (oracle.interleave([x4[0], x4[1]]), oracle.interleave([y4[0], y4[1]]))

# Also LOUD multi-tone!
N_loud = 16384
lf_loud_L = [0.6 * math.sin(2*math.pi*100*i/48000) + 0.5 * math.sin(2*math.pi*373*i/48000) + 0.4 * math.sin(2*math.pi*1234*i/48000) for i in range(N_loud)]
lf_loud_R = [0.6 * math.sin(2*math.pi*131*i/48000) + 0.5 * math.sin(2*math.pi*419*i/48000) + 0.4 * math.sin(2*math.pi*1567*i/48000) for i in range(N_loud)]
loud_in = oracle.interleave([array.array("f", lf_loud_L), array.array("f", lf_loud_R)])
loud_ref = oracle.run_box("ControlFreakLF", loud_in, 2, block_size=512)
data["LOUD_multitone"] = (loud_in, loud_ref)

import struct
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def stats(a, b):
    ss = se = ma = 0.0; nd = mu = 0
    for x, y in zip(a, b):
        e = y - x; ss += x*x; se += e*e
        if abs(e) > ma: ma = abs(e)
        ux, uy = f2u(x), f2u(y)
        if ux != uy:
            nd += 1
            ix = -(ux & 0x7fffffff) if (ux & 0x80000000) else ux
            iy = -(uy & 0x7fffffff) if (uy & 0x80000000) else uy
            u = abs(ix - iy)
            if u > mu: mu = u
    snr = 10*math.log10(ss/(se+1e-30)) if se > 0 else float("inf")
    return nd, len(a), mu, ma, snr

src_path = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage09_cfrk.c")
orig = src_path.read_text()

p18_old_str = """static const float TP_P18_K[12] = { /* k = -5..+6 */
    -0.0089850520f,  0.0161201730f, -0.0288049400f,  0.0515317510f,
    -0.1107269770f,  1.0523042679f,  0.1486490970f, -0.0643485110f,
     0.0359400550f, -0.0212733970f,  0.0118919110f,  0.0018498190f
};"""
p18_ols_str = """static const float TP_P18_K[12] = { /* k = -5..+6 (150-vector OLS) */
    -0.0089850111f,  0.0161201051f, -0.0288048585f,  0.0515317079f,
    -0.1107271057f,  1.0523042679f,  0.1486492019f, -0.0643485932f,
     0.0359400729f, -0.0212733259f,  0.0118919288f,  0.0018498895f
};"""

# Quick test via compiled helper in scratch dir (don't touch stage09_cfrk.c yet)
from stages.stage09_cfrk import Stage09ControlFreak

_bench_idx = 0
def bench(label, c_code):
    global _bench_idx
    _bench_idx += 1
    tmp_c = Path(f"/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tmp_s09_{_bench_idx}.c")
    tmp_so = Path(f"/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/tmp_s09_{_bench_idx}.dylib")
    tmp_c.write_text(c_code)
    subprocess.check_call(["clang", "-O2", "-fPIC", "-shared", str(tmp_c), "-framework", "Accelerate", "-lm", "-o", str(tmp_so)])
    lib = ctypes.CDLL(str(tmp_so))
    lib.cfrk_create.restype = ctypes.c_void_p
    lib.cfrk_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, ctypes.c_double, ctypes.c_double]
    lib.cfrk_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.cfrk_destroy.argtypes = [ctypes.c_void_p]
    # Get LF params from introspect
    p = oracle.get_box_params_by_name("AID37_general", "ControlFreakLF")
    print(f"\n=== {label} ===")
    for t, (xin, yref) in data.items():
        st = lib.cfrk_create(48000.0, int(round(p["Enable limiter"])), int(round(p["Enable output saturation"])),
                             int(round(p["Saturation oversampling mode"])), int(round(p["Saturation Flavor"])),
                             int(round(p["TruePeak"])), float(p["Threshold"]), float(p["Max saturation"]),
                             float(p["Lookahead"]), float(p["FastGainReleaseTime"]), float(p["DeEsser frequency"]),
                             float(p["DeEsser strength"]), float(p["DeEsser quality"]))
        out = array.array("f", [0.0]*len(xin))
        lib.cfrk_process_interleaved(st, xin.buffer_info()[0], out.buffer_info()[0], len(xin)//2, 512)
        lib.cfrk_destroy(st)
        nd, tot, mu, ma, snr = stats(yref, out)
        print(f"  {t:28s}: diffs={nd:5d}/{tot:<7d} max_ulp={mu:2d} max_abs={ma:.3e} SNR={snr:6.2f} dB")

# Candidate C0: current on disk (P18_ols + P38_ols, P=12)
bench("C0: P18_ols + P38_ols, P=12 (current)", orig)
# Candidate A: P18_old + P38_ols, P=12
assert p18_ols_str in orig
bench("A:  P18_old + P38_ols, P=12", orig.replace(p18_ols_str, p18_old_str))

def make_p16(code):
    assert "float tp_phases[4][12];" in code
    code = code.replace("float tp_phases[4][12];", "float tp_phases[4][16];")
    old_init = """    for (int m = 0; m < 12; m++) {
        /* k = 6 - m maps m=0..11 -> k=+6..-5 (index k+5 = 11-m) */
        st->tp_phases[0][m] = TP_P18_K[11 - m]; /* Phase 1/8 */
        st->tp_phases[1][m] = TP_P38_K[11 - m]; /* Phase 3/8 */
        /* k = m - 5 maps m=0..11 -> k=-5..+6 (index k+5 = m) */
        st->tp_phases[2][m] = TP_P38_K[m];      /* Phase 5/8 */
        st->tp_phases[3][m] = TP_P18_K[m];      /* Phase 7/8 */
    }"""
    new_init = """    for (int p = 0; p < 4; p++) for (int m = 0; m < 16; m++) st->tp_phases[p][m] = 0.0f;
    for (int m = 0; m < 12; m++) {
        st->tp_phases[0][11 - m] = TP_P18_K[11 - m];
        st->tp_phases[1][11 - m] = TP_P38_K[11 - m];
        st->tp_phases[2][11 - m] = TP_P38_K[m];
        st->tp_phases[3][11 - m] = TP_P18_K[m];
    }"""
    assert old_init in code
    code = code.replace(old_init, new_init)
    code = code.replace("malloc((block_size + 11) * sizeof(float))", "malloc((block_size + 15) * sizeof(float))")
    old_conv = """                    memcpy(tp_pad, st->tp_hist[c], 11 * sizeof(float));
                    memcpy(tp_pad + 11, chs[c], n * sizeof(float));
                    memcpy(st->tp_hist[c], tp_pad + n, 11 * sizeof(float));
                    for (int p = 0; p < 4; p++) {
                        vDSP_conv(tp_pad, 1, st->tp_phases[p] + 11, -1, tp_out, 1, (vDSP_Length)n, 12);"""
    new_conv = """                    memcpy(tp_pad, st->tp_hist[c], 11 * sizeof(float));
                    memcpy(tp_pad + 11, chs[c], n * sizeof(float));
                    memset(tp_pad + 11 + n, 0, 4 * sizeof(float));
                    memcpy(st->tp_hist[c], tp_pad + n, 11 * sizeof(float));
                    for (int p = 0; p < 4; p++) {
                        vDSP_conv(tp_pad, 1, st->tp_phases[p], 1, tp_out, 1, (vDSP_Length)n, 16);"""
    assert old_conv in code
    return code.replace(old_conv, new_conv)

bench("B:  P18_old + P38_ols, P=16 F=+1 (lz=4)", make_p16(orig.replace(p18_ols_str, p18_old_str)))
bench("C:  P18_ols + P38_ols, P=16 F=+1 (lz=4)", make_p16(orig))
