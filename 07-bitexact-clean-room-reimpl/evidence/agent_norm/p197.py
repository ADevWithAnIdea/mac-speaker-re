import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")

# Build an instrumented copy of stage01_norm.c that dumps per-512-block trace:
# [L_det1, L_det2, L_det3, L_I, L_gate_ref, cdf, tau, L_m]
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()
# Add trace function to a scratch C file
trace_c = c_src + r"""
void norm_trace_512(
    NormState *st,
    const float *in2,
    float *out2,
    size_t n_frames,
    double *tr8 /* 8 doubles per 512-block: d1, d2, d3, LI, Lgate, Lm, det3_k, Lfast */
) {
    size_t nb = n_frames / 512;
    for (size_t b = 0; b < nb; b++) {
        norm_process_interleaved(st, in2 + b * 1024, out2 + b * 1024, 512, 512);
        double Lgate = 10.0 * log10(st->p_gate > 1e-18 ? st->p_gate : 1e-18) - 0.691;
        double Lfast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
        tr8[b*8+0] = st->L_det1;
        tr8[b*8+1] = st->L_det2;
        tr8[b*8+2] = st->L_det3;
        tr8[b*8+3] = st->L_I;
        tr8[b*8+4] = Lgate;
        tr8[b*8+5] = st->L_d3_track;
        tr8[b*8+6] = (double)st->det3_k;
        tr8[b*8+7] = Lfast;
    }
}
"""
tc_path = SCRATCH / "p197_trace.c"
tso_path = SCRATCH / "libp197_trace.dylib"
tc_path.write_text(trace_c)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(tc_path), "-framework", "Accelerate", "-lm", "-o", str(tso_path)], check=True)
lib = ctypes.CDLL(str(tso_path))
lib.norm_create.argtypes = [
    ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_trace_512.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t, ctypes.POINTER(ctypes.c_double)
]

def bspline3(u):
    a = abs(u)
    if a < 1.0: return 2.0/3.0 - a*a + 0.5*a*a*a
    if a < 2.0: t = 2.0 - a; return t*t*t/6.0
    return 0.0
def pwl(L):
    if L <= -29.0: return 8.0
    if L <= -12.0: return -(8.0/17.0)*(L+12.0)
    return -(2.0/12.0)*(L+12.0)
def eval_bs(L):
    k0 = math.floor((L+12.0)/5.5)
    return sum(pwl(-12.0+5.5*k)*bspline3((L-(-12.0+5.5*k))/5.5) for k in range(k0-1, k0+3))
def inv_bs(gdb):
    lo, hi = -45.0, 20.0
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if eval_bs(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)

def inspect_clip(clip, b_lo, b_hi, step=1):
    d = oracle.CAPTURES_DIR / f"{clip}_v100_Poff"
    xin = oracle.read_f32(d / "00_in.f32")
    ref = oracle.read_f32(d / "01_Norm.f32")
    nf = len(xin) // 2
    nb = nf // 512
    out = array.array("f", [0.0]) * (2 * nf)
    tr = (ctypes.c_double * (8 * nb))()
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib.norm_trace_512(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(out)).from_buffer(out), nf, tr)
    lib.norm_destroy(st)
    print(f"\n=== {clip} b={b_lo}..{b_hi} (step={step}) ===")
    for b in range(b_lo, min(b_hi+1, nb), step):
        i0, i1 = b*512+256, b*512+512
        ei = sum(xin[2*(i-144)]**2 + xin[2*(i-144)+1]**2 for i in range(i0, i1)) if b >= 1 else 0.0
        er = sum(ref[2*i]**2 + ref[2*i+1]**2 for i in range(i0, i1))
        ep = sum(out[2*i]**2 + out[2*i+1]**2 for i in range(i0, i1))
        if ei < 1e-12:
            Lo_s = "  SIL  "; err_s = "   ---"
        else:
            Lo = inv_bs(10*math.log10(max(er/ei, 1e-18)))
            Lp = inv_bs(10*math.log10(max(ep/ei, 1e-18)))
            Lo_s = f"{Lo:7.3f}"; err_s = f"{Lp-Lo:+6.3f}"
        d1,d2,d3,LI,Lg,dt,dk,Lf = tr[b*8:b*8+8]
        print(f"  b={b:4d} (k={int(dk):3d}): Lo={Lo_s} err={err_s} | d1={d1:7.3f} d2={d2:7.3f} d3={d3:7.3f} LI={LI:7.3f} | Lg={Lg:6.2f} Lf={Lf:6.2f}")

inspect_clip("step_transients", 340, 445, step=4)
inspect_clip("stepped_pink", 1140, 1495, step=16)
inspect_clip("speech", 380, 520, step=4)
inspect_clip("system_sounds", 640, 1100, step=16)
