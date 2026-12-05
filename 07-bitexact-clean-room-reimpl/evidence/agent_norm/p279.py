"""p279: Pinpoint exact mechanisms behind:
  A. speech bs=64/128/256/512 overshoot at s=217728..218112 (and quiet-onset 4c across bs!)
  B. music_synth b=774..776 & speech b=154..166 (rise-unlock signal!)
  C. system_sounds k4=122..133 (silence gate & b=1052..1056)
"""
import array
import ctypes
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
SRC_C = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

def gain_db_by_block(y: array.array, x: array.array, bs: int) -> list[float]:
    n_blk = (len(x) // 2) // bs
    out = []
    for b in range(n_blk):
        s0 = max(144, b * bs + bs // 2)
        s1 = (b + 1) * bs
        num = den = 0.0
        for i in range(s0, s1):
            xl, xr = x[2 * (i - 144)], x[2 * (i - 144) + 1]
            yl, yr = y[2 * i], y[2 * i + 1]
            num += yl * xl + yr * xr
            den += xl * xl + xr * xr
        out.append(20.0 * math.log10(max(num / den, 1e-12)) if den > 1e-14 else float("nan"))
    return out

# --- A. Quiet-onset 4c across bs = 64, 128, 256, 512 ---
print("=== A1. Synthetic quiet-onset 4c across bs=64, 128, 256, 512 ===")
n_sil = 100 * 512
n_q = 50 * 512
a40 = 10.0 ** (-40.0 / 20.0)
x_on = array.array("f", [0.0] * (2 * (n_sil + n_q)))
for i in range(n_sil, n_sil + n_q):
    s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * a40
    x_on[2 * i] = s
    x_on[2 * i + 1] = s

for bs in (64, 128, 256, 512):
    ref = oracle.run_box("Norm", x_on, 2, block_size=bs)
    prd = Stage01Norm.from_introspect("Norm").process_interleaved(x_on, 2, bs)
    res = oracle.compare_f32(ref, prd)
    gr = gain_db_by_block(ref, x_on, bs)
    # find first block where G_ref > 3.0 (initial L=-18 -> G=2.82 dB, -1.5 dB -> G=3.53 dB)
    jumps = [(b, b*bs, gr[b]) for b in range(len(gr)) if not math.isnan(gr[b]) and abs(gr[b] - 2.8235) > 0.05]
    first_j = jumps[0] if jumps else None
    max_g = max((g for g in gr if not math.isnan(g)), default=0.0)
    print(f"  bs={bs:3d}: SNR={res['snr_db']:6.2f} dB, first_jump={first_j}, max_G_ref={max_g:.5f}")
    if jumps:
        for b, s, g in jumps[:6]:
            print(f"      b={b:4d} (s={s:6d}, dt_from_sil={s-n_sil:5d}): G_ref={g:.5f}")

# --- A2. speech bs=64 around s=217000..219200 ---
print("\n=== A2. speech bs=64 around s=217408..218624 ===")
cap = oracle.CAPTURES_DIR / "speech_v100_Poff"
xin_sp = oracle.read_f32(cap / "00_in.f32")
ref64 = oracle.run_box("Norm", xin_sp, 2, block_size=64)
gr64 = gain_db_by_block(ref64, xin_sp, 64)
for b in range(217408 // 64, 218624 // 64):
    print(f"  b64={b:4d} (s={b*64:6d}, %512={(b*64)%512:3d}): G_ref64={gr64[b]:8.5f}")

# --- B & C: Instrument stage01_norm.c to trace internal B3 variables on music_synth, speech, system_sounds ---
print("\n=== B & C. Trace internal variables via instrumented C helper ===")
TRACE_HOOK_4096 = """        if (wg > 1e-9) {
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            fprintf(stderr, "K4=%3d s=%7llu Lm=%7.3f Lgr=%7.3f bmin=%3d LI=%7.3f Ltr=%7.3f Lf=%7.3f tau=%.3f R=%.3f\\n",
                    st->det3_k, (unsigned long long)st->sample_idx, L_m, L_gate_ref, b_min, st->L_I, st->L_d3_track, L_fast, tau, Wgt>1e-12?Wlt/Wgt:0.0);"""

OLD_4096 = """        if (wg > 1e-9) {
            st->L_I = 10.0 * log10((pg / wg) > 1e-18 ? (pg / wg) : 1e-18) - 0.691;
            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);"""

code = "#include <stdio.h>\n" + SRC_C.replace(OLD_4096, TRACE_HOOK_4096)
# Also print when L_m <= -70 at k>=4
OLD_GATE = "    if (st->det3_k >= 4 && L_m > -70.0) {"
NEW_GATE = """    if (st->det3_k >= 120 && st->det3_k <= 135 && L_m <= -70.0) {
        fprintf(stderr, "K4=%3d s=%7llu GATED Lm=%7.3f Lgr=%7.3f LI=%7.3f Ltr=%7.3f\\n",
                st->det3_k, (unsigned long long)st->sample_idx, L_m, L_gate_ref, st->L_I, st->L_d3_track);
    }
    if (st->det3_k >= 4 && L_m > -70.0) {"""
code = code.replace(OLD_GATE, NEW_GATE)
# Add filter env var for K4 range
cpath = SCRATCH / "tmp_trace279.c"
dpath = SCRATCH / "tmp_trace279.dylib"
cpath.write_text(code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm", str(cpath), "-o", str(dpath)], check=True)

# Run trace in a short subprocess so we can capture stderr cleanly
runner = f"""
import array, ctypes, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
lib = ctypes.CDLL("{dpath}")
lib.norm_create.restype = ctypes.c_void_p
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                            ctypes.c_double, ctypes.c_int]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
lib.norm_destroy.argtypes = [ctypes.c_void_p]
clip = sys.argv[1]
xin = oracle.read_f32(oracle.CAPTURES_DIR / (clip + "_v100_Poff") / "00_in.f32")
st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
out = array.array("f", [0.0] * len(xin))
lib.norm_process_interleaved(st, xin.buffer_info()[0], out.buffer_info()[0], len(xin)//2, 512)
lib.norm_destroy(st)
"""
for clip, k_lo, k_hi in [("system_sounds", 120, 134), ("music_synth", 93, 102), ("speech", 17, 23)]:
    p = subprocess.run(["python3", "-c", runner, clip], capture_output=True, text=True, check=True)
    print(f"\n--- Trace {clip} K4={k_lo}..{k_hi} ---")
    for line in p.stderr.splitlines():
        if line.startswith("K4="):
            k = int(line[3:6])
            if k_lo <= k <= k_hi:
                print("  " + line)
os.remove(cpath)
os.remove(dpath)
