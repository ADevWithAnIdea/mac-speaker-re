"""p282: Surgical diagnosis of:
  1. B3 sd k=24..42 & up k=168..182 (exact L_ref vs L_I vs L_fast & 2 kHz phase!)
  2. End-of-chunk / pf_hop_max / sample_idx+1 rise-unlock on music_synth, speech, sd, up, 5trk
  3. system_sounds K4=123..133 with gated p_gate (+ check p_gate quiet-onset shift)
  4. speech s=215040..220160: print L_det1, L_det2, L_det3, L_I, L_fast vs Oracle L_ref at bs=64/128/256/512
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

def inv_curve_L(g_lin: float, T=-12.0, M=8.0, U=9.0, D=10.0, h=5.5) -> float:
    gdb = 20.0 * math.log10(max(g_lin, 1e-12))
    def pwl(L):
        if L <= T - (M + U): return M
        if L <= T: return -(M / (M + U)) * (L - T)
        return -((abs(T) - D) / abs(T)) * (L - T)
    def bs3(u):
        a = abs(u)
        if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
        if a < 2.0: t = 2.0 - a; return t*t*t/6.0
        return 0.0
    def f(L):
        k0 = int(math.floor((L - T) / h))
        return sum(pwl(T + k*h) * bs3((L - (T + k*h))/h) for k in range(k0-1, k0+3))
    lo, hi = -70.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def gain_L_by_block(y: array.array, x: array.array, bs: int) -> list[float]:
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
        out.append(inv_curve_L(num / den) if den > 1e-14 else float("nan"))
    return out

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

# --- 1. sd k=24..40 & up k=168..180 exact L_ref vs L_prd ---
x_sd = make_sine_seg([(120 * 4096, -14.0), (120 * 4096, -34.0)])
x_up = make_sine_seg([(120 * 4096, -28.0), (120 * 4096, -22.0)])
ref_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
ref_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
prd_sd = Stage01Norm.from_introspect("Norm").process_interleaved(x_sd, 2, 512)
prd_up = Stage01Norm.from_introspect("Norm", exp_reset_lkfs=-28.0).process_interleaved(x_up, 2, 512)

Lr_sd = gain_L_by_block(ref_sd, x_sd, 512)
Lp_sd = gain_L_by_block(prd_sd, x_sd, 512)
print("=== 1a. B3 step-down (-14 dBFS, p28=-18) k=24..38 ===")
for k in range(24, 39):
    b = 8 * k
    print(f"  k={k:3d} (b={b:4d}): L_ref={Lr_sd[b]:10.6f}  L_prd={Lp_sd[b]:10.6f}  diff={Lp_sd[b]-Lr_sd[b]:+9.6f}")

Lr_up = gain_L_by_block(ref_up, x_up, 512)
Lp_up = gain_L_by_block(prd_up, x_up, 512)
print("\n=== 1b. B3 step-up (-28 -> -22 dBFS) k=168..180 ===")
for k in range(168, 181):
    b = 8 * k
    print(f"  k={k:3d} (b={b:4d}): L_ref={Lr_up[b]:10.6f}  L_prd={Lp_up[b]:10.6f}  diff={Lp_up[b]-Lr_up[b]:+9.6f}")

# --- 2. Test rise-unlock timing (start vs end of chunk, max over 512, +0.691, clamp vs binary) + gated p_gate ---
print("\n=== 2. Combined rise-unlock & gated p_gate tests ===")
clips = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
clip_data = []
for clip in clips:
    cd = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    clip_data.append((clip, oracle.read_f32(cd / "00_in.f32"), oracle.read_f32(cd / "01_Norm.f32")))

# Base C with gated p_gate
OLD_PGATE = """    /* 1.000 s relative-gate reference LPF directly on delayed p_m (initialized at 0.0) */
    st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;"""
GATED_PGATE = """    if (st->det3_k >= 4 && L_m > -70.0) {
        st->p_gate = st->a_gate * st->p_gate + (1.0 - st->a_gate) * p_m;
    }
    double L_gate_ref = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;"""

OLD_ONSET_FIFO = """            for (int j = 0; j < DET3_FIFO_LEN; j++) {
                st->pm_fifo[j] *= sc;
            }"""
NEW_ONSET_PGATE = """            for (int j = 0; j < DET3_FIFO_LEN; j++) {
                st->pm_fifo[j] *= sc;
            }
            st->p_gate *= sc;"""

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

# Also test: what if rise-unlock uses L_fast at the END of the 512-sample chunk (inside step_512_end, AFTER step_4096!)?
#Wait: in our loop, sample_idx==4096 is i=0 of chunk 8 (which spans 4096..4607).
# At i=0, st->p_fast is pf_buf[0]. At i=511 (end of chunk 8), st->p_fast is pf_buf[511]!
# And what if rise-unlock checks pf_hop_max (the chunk's Branch 1 max over 64-hops) ONCE AT THE END OF THE CHUNK?!
OLD_COMBINE = """            double m = st->L_det1;
            if (st->L_det2 > m) m = st->L_det2;
            if (st->L_det3 > m) m = st->L_det3;
            st->L_eff = m;"""

def eval_c(tag, code):
    cpath = SCRATCH / f"tmp_282_{abs(hash(tag))%100000}.c"
    dpath = SCRATCH / f"tmp_282_{abs(hash(tag))%100000}.dylib"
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
        st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 80.0 if False else 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
        out = array.array("f", [0.0] * len(xin))
        lib.norm_process_interleaved(st, xin.buffer_info()[0], out.buffer_info()[0], len(xin)//2, 512)
        lib.norm_destroy(st)
        return out
    s_sd = oracle.compare_f32(ref_sd, run_one(x_sd, -18.0))["snr_db"]
    s_up = oracle.compare_f32(ref_up, run_one(x_up, -28.0))["snr_db"]
    snrs = [oracle.compare_f32(ref, run_one(xin, -18.0))["snr_db"] for _, xin, ref in clip_data]
    print(f"  {tag:48s} | sd={s_sd:5.2f} up={s_up:5.2f} | 5trk={sum(snrs)/5:5.2f} ({', '.join(f'{v:.1f}' for v in snrs)})")
    os.remove(cpath)
    os.remove(dpath)

base_g = SRC_C.replace(OLD_PGATE, GATED_PGATE)
eval_c("gated p_gate only", base_g)
eval_c("gated p_gate + onset p_gate*=sc", base_g.replace(OLD_ONSET_FIFO, NEW_ONSET_PGATE))

# Test rise-unlock at end-of-chunk using pf_hop_max (same signal Branch 1 uses!)
END_CHUNK_UNLOCK = """            if (hop64_cnt > 0 && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                double Lf_chk = 10.0 * log10((double)pf_hop_max > 1e-12 ? (double)pf_hop_max : 1e-12);
                if ((Lf_chk - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                    st->L_det3 = st->L_d3_track;
                }
            }
""" + OLD_COMBINE

END_CHUNK_UNLOCK_CLAMP = """            if (hop64_cnt > 0 && st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                double Lf_chk = 10.0 * log10((double)pf_hop_max > 1e-12 ? (double)pf_hop_max : 1e-12);
                if ((Lf_chk - 2.0) > st->L_d3_track) {
                    double cand = Lf_chk - 2.0;
                    st->L_d3_track = (cand < st->L_I) ? cand : st->L_I;
                    st->L_det3 = st->L_d3_track;
                }
            }
""" + OLD_COMBINE

NO_512_UNLOCK = "/* moved to end of chunk */"
NO_4096_RISE = """            if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }"""

OLD_4096_BOTH = """            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }"""

eval_c("gated + end-of-chunk pf_hop_max binary", base_g.replace(OLD_512_UNLOCK, NO_512_UNLOCK).replace(OLD_4096_BOTH, NO_4096_RISE).replace(OLD_COMBINE, END_CHUNK_UNLOCK))
eval_c("gated + end-of-chunk pf_hop_max clamp", base_g.replace(OLD_512_UNLOCK, NO_512_UNLOCK).replace(OLD_4096_BOTH, NO_4096_RISE).replace(OLD_COMBINE, END_CHUNK_UNLOCK_CLAMP))

# Test max(p_fast) over PREVIOUS 512 (8 hops) ONLY in 4096, instantaneous in 512
MAX8_4096 = """            double pmax = (double)st->p_fast;
            for (int jj = 0; jj < 8; jj++) {
                double v = st->pf64_ring[(st->pf64_idx - 1 - jj) & (DET3_PF64_RING - 1)];
                if (v > pmax) pmax = v;
            }
            double L_fast = 10.0 * log10(pmax > 1e-18 ? pmax : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            }"""
eval_c("gated + max8 in 4096 only, inst in 512", base_g.replace(OLD_4096_UNLOCK, MAX8_4096))

# Test: what if L_fast uses L_f2 = 10*log10(p_fast) - 0.691 - 1.309? Or max over 4/6/8/10/12/16 hops?
for nh in (2, 4, 6, 8, 12, 16):
    c4 = MAX8_4096.replace("jj < 8", f"jj < {nh}")
    c5 = OLD_512_UNLOCK.replace("double L_fast = 10.0 * log10((double)st->p_fast > 1e-12 ? (double)st->p_fast : 1e-12);",
                                f"double pm5 = (double)st->p_fast; for (int jj=0;jj<{nh};jj++){{double v=st->pf64_ring[(st->pf64_idx-1-jj)&(DET3_PF64_RING-1)]; if(v>pm5)pm5=v;}} double L_fast = 10.0 * log10(pm5 > 1e-12 ? pm5 : 1e-12);")
    eval_c(f"gated + max{nh} hops (={nh*64} samp) both", base_g.replace(OLD_4096_UNLOCK, c4).replace(OLD_512_UNLOCK, c5))

# Test: what if rise-unlock checks L_fast at the END of the 512 block (pf_buf[n-1]) instead of start (pf_buf[0])?
END_PF_UNLOCK = """            if (st->det3_k >= 5 && st->L_I > st->L_d3_track) {
                double Lf_end = 10.0 * log10((double)st->p_fast > 1e-12 ? (double)st->p_fast : 1e-12);
                if ((Lf_end - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                    st->L_det3 = st->L_d3_track;
                }
            }
""" + OLD_COMBINE
eval_c("gated + end-of-chunk p_fast binary", base_g.replace(OLD_512_UNLOCK, NO_512_UNLOCK).replace(OLD_4096_BOTH, NO_4096_RISE).replace(OLD_COMBINE, END_PF_UNLOCK))
