"""p280: Targeted clean-room probes for the 3 remaining Branch 3 mysteries:
  1. Synthetic silence -> X dBFS across X = -50..-22 and bs = 64, 128, 256, 512 (quiet-onset exact rule!)
  2. system_sounds k4=124..134 with -110 dB DC probe to read G_ref during silence at k4=130, 131
  3. Rise-unlock candidates (max_4096, max_512, slow LPF of p_fast, hold) on music_synth, speech, sd, up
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

# --- 1. Synthetic quiet-onset across levels & bs ---
print("=== 1. Synthetic quiet-onset (silence -> X dBFS, p28=-14) across X & bs ===")
n_sil = 100 * 512
n_q = 20 * 512
for lvl in (-40.0, -30.0, -28.0, -25.0):
    amp = 10.0 ** (lvl / 20.0)
    x = array.array("f", [0.0] * (2 * (n_sil + n_q)))
    for i in range(n_sil, n_sil + n_q):
        s = math.sin(2.0 * math.pi * 1000.0 * i / SR) * amp
        x[2 * i] = s
        x[2 * i + 1] = s
    print(f"  --- lvl={lvl} dBFS (p28=-14, init G=0.941 dB) ---")
    for bs in (64, 128, 256, 512):
        ref = oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 28, -14.0)])
        gr = gain_db_by_block(ref, x, bs)
        # print transitions in s = n_sil .. n_sil + 3072
        b0 = n_sil // bs
        b1 = (n_sil + 3072) // bs
        seq = [(b*bs - n_sil, round(gr[b], 4)) for b in range(b0, b1) if not math.isnan(gr[b])]
        # compress runs
        comp = []
        for dt, g in seq:
            if not comp or abs(g - comp[-1][1]) > 0.01:
                comp.append((dt, g))
        print(f"    bs={bs:3d}: {comp[:10]}")

# --- 2. system_sounds k4=124..134 with tiny DC probe ---
print("\n=== 2. system_sounds k4=123..133 with tiny 1e-6 DC probe ===")
cap = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
xin = oracle.read_f32(cap / "00_in.f32")
xin_p = array.array("f", xin)
dc = 1e-6  # -120 dBFS, way below -70 LKFS gate
for i in range(len(xin_p)):
    xin_p[i] += dc
ref_p = oracle.run_box("Norm", xin_p, 2, block_size=512)
prd_p = Stage01Norm.from_introspect("Norm").process_interleaved(xin_p, 2, 512)
gr_p = gain_db_by_block(ref_p, xin_p, 512)
gp_p = gain_db_by_block(prd_p, xin_p, 512)
for k in range(123, 134):
    b = 8 * k
    prev_r = gr_p[8*(k-1)] if k > 123 else gr_p[b]
    prev_p = gp_p[8*(k-1)] if k > 123 else gp_p[b]
    print(f"  K4={k:3d} (b={b:4d}): G_ref={gr_p[b]:8.5f} (step={gr_p[b]-prev_r:+7.5f}) | G_prd={gp_p[b]:8.5f} (step={gp_p[b]-prev_p:+7.5f}) | dG={gp_p[b]-gr_p[b]:+8.5f}")

# --- 3. Test rise-unlock candidates on music_synth, speech, sd, up, 5-track mean ---
print("\n=== 3. Rise-unlock candidates (max over 4096/512 vs instantaneous L_fast vs LPF) ===")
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
x_up = make_sine_seg([(120 * 4096, -28.0), (120 * 4096, -22.0)])
ref_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
ref_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])

clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
clip_data = []
for clip in clips:
    cd = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    clip_data.append((clip, oracle.read_f32(cd / "00_in.f32"), oracle.read_f32(cd / "01_Norm.f32")))

# Candidate variants of rise-unlock:
# (a) baseline (instantaneous L_fast at %512 and %4096)
# (b) max(p_fast) over last 8 x 64 hops (=512 samples) at %512 and %4096
# (c) max(p_fast) over last 64 x 64 hops (=4096 samples) at %4096, last 8 hops at %512
# (d) max(p_fast) over last 32 x 64 hops (=2048 samples)
# (e) max(p_fast) over last 64 x 64 hops (=4096 samples) at BOTH %512 and %4096
# (f) L_fast - 2.0 >= L_d3_track (instead of >= L_I!)
# (g) clamp L_d3_track = fmin(L_I, L_fast - 2.0) ONLY inside step_4096 (not at 512!)
# (h) L_fast - 2.0 >= L_I with a slow 1-pole LPF on p_fast (tau = 0.08, 0.10, 0.15, 0.20 s)

OLD_4096_UNLOCK = """            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            }"""

OLD_512_UNLOCK = """                    if (st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                        double L_fast = 10.0 * log10((double)st->p_fast > 1e-12 ? (double)st->p_fast : 1e-12);
                        if ((L_fast - 2.0) >= st->L_I) {
                            st->L_d3_track = st->L_I;
                            st->L_det3 = st->L_d3_track;
                        }
                    }"""

assert OLD_4096_UNLOCK in SRC_C
assert OLD_512_UNLOCK in SRC_C

def make_max_code(nhops, use_clamp=False, cmp_track=False):
    rhs = "st->L_d3_track" if cmp_track else "st->L_I"
    body = (
        f"double pmax = (double)st->p_fast;\n"
        f"for (int jj = 0; jj < {nhops}; jj++) {{\n"
        f"    double v = st->pf64_ring[(st->pf64_idx - 1 - jj) & (DET3_PF64_RING - 1)];\n"
        f"    if (v > pmax) pmax = v;\n"
        f"}}\n"
        f"double L_fast = 10.0 * log10(pmax > 1e-18 ? pmax : 1e-18);\n"
    )
    if use_clamp:
        return body + (
            f"if (st->L_I > st->L_d3_track) {{\n"
            f"    if ((L_fast - 2.0) > st->L_d3_track) {{\n"
            f"        double cand = (L_fast - 2.0);\n"
            f"        st->L_d3_track = (cand < st->L_I) ? cand : st->L_I;\n"
            f"    }}\n"
            f"}}\n"
        )
    else:
        return body + (
            f"if (st->L_I > st->L_d3_track) {{\n"
            f"    if ((L_fast - 2.0) >= {rhs}) {{\n"
            f"        st->L_d3_track = st->L_I;\n"
            f"    }}\n"
            f"}}\n"
        )

def make_512_code(nhops, use_clamp=False, cmp_track=False):
    rhs = "st->L_d3_track" if cmp_track else "st->L_I"
    if nhops == 0:
        pmax_c = "double pmax = (double)st->p_fast;"
    else:
        pmax_c = (
            f"double pmax = (double)st->p_fast;\n"
            f"for (int jj = 0; jj < {nhops}; jj++) {{\n"
            f"    double v = st->pf64_ring[(st->pf64_idx - 1 - jj) & (DET3_PF64_RING - 1)];\n"
            f"    if (v > pmax) pmax = v;\n"
            f"}}"
        )
    if use_clamp:
        return (
            f"if (st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {{\n"
            f"    {pmax_c}\n"
            f"    double L_fast = 10.0 * log10(pmax > 1e-12 ? pmax : 1e-12);\n"
            f"    if ((L_fast - 2.0) > st->L_d3_track) {{\n"
            f"        double cand = (L_fast - 2.0);\n"
            f"        st->L_d3_track = (cand < st->L_I) ? cand : st->L_I;\n"
            f"        st->L_det3 = st->L_d3_track;\n"
            f"    }}\n"
            f"}}"
        )
    else:
        return (
            f"if (st->sample_idx > 0ULL && st->det3_k >= 5 && st->L_I > st->L_d3_track) {{\n"
            f"    {pmax_c}\n"
            f"    double L_fast = 10.0 * log10(pmax > 1e-12 ? pmax : 1e-12);\n"
            f"    if ((L_fast - 2.0) >= {rhs}) {{\n"
            f"        st->L_d3_track = st->L_I;\n"
            f"        st->L_det3 = st->L_d3_track;\n"
            f"    }}\n"
            f"}}"
        )

variants = [
    ("baseline (inst, >=L_I)", OLD_4096_UNLOCK, OLD_512_UNLOCK),
    ("inst, >=L_d3_track", make_max_code(0, False, True), make_512_code(0, False, True)),
    ("inst, clamp in 4096 only", make_max_code(0, True, False), OLD_512_UNLOCK),
    ("max 8 hops (512 samp) both", make_max_code(8, False, False), make_512_code(8, False, False)),
    ("max 64 hops (4096) in 4096, 8 in 512", make_max_code(64, False, False), make_512_code(8, False, False)),
    ("max 64 hops (4096) in 4096, inst in 512", make_max_code(64, False, False), OLD_512_UNLOCK),
    ("max 32 hops (2048) in 4096, inst in 512", make_max_code(32, False, False), OLD_512_UNLOCK),
    ("max 64 hops (4096) in BOTH", make_max_code(64, False, False), make_512_code(64, False, False)),
    ("max 8 hops, clamp in 4096 only", make_max_code(8, True, False), make_512_code(8, False, False)),
    ("max 64 hops, clamp in 4096 only", make_max_code(64, True, False), make_512_code(8, False, False)),
    ("max 64 hops (4096) in 4096, >=L_d3_track", make_max_code(64, False, True), make_512_code(8, False, True)),
]

for idx, (tag, c4, c5) in enumerate(variants):
    code = SRC_C.replace(OLD_4096_UNLOCK, c4).replace(OLD_512_UNLOCK, c5)
    cpath = SCRATCH / f"tmp_280_{idx}.c"
    dpath = SCRATCH / f"tmp_280_{idx}.dylib"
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
    s_up = oracle.compare_f32(ref_up, run_one(x_up, -28.0))["snr_db"]
    snrs = [oracle.compare_f32(ref, run_one(xin, -18.0))["snr_db"] for _, xin, ref in clip_data]
    print(f"  {tag:42s} | sd={s_sd:6.2f} up={s_up:6.2f} | 5trk={sum(snrs)/5:6.2f} ({', '.join(f'{v:.1f}' for v in snrs)})")
    os.remove(cpath)
    os.remove(dpath)
