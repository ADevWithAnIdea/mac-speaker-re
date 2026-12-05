import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")

# Instrument step_4096 to print every k in selected ranges
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()
# Replace step_4096 with verbose version writing into a global log buffer
hook = """
static double g_klog[512][8]; /* k -> [Lm, Lgate, cdf, tau, LI, d3_track, b_min_L, Wtot] */
static void step_4096_orig(NormState *st);
"""
# Actually let's just build a tiny standalone analyzer in Python using the exact p512_ring from stage01_norm!
# Even better: add a small C helper to p197_trace.c that logs per-k stats from step_4096!
c_mod = c_src.replace(
    "static void step_4096(NormState *st) {",
    "static double g_klog[512][8];\nstatic void step_4096(NormState *st) {"
).replace(
    "    /* Absolute gate on L_m > -70.0 LKFS, active from det3_k >= 4 */",
    "    if (st->det3_k < 512) { g_klog[st->det3_k][0]=L_m; g_klog[st->det3_k][1]=L_gate_ref; g_klog[st->det3_k][2]=-1; g_klog[st->det3_k][3]=0; g_klog[st->det3_k][4]=st->L_I; g_klog[st->det3_k][5]=st->L_d3_track; g_klog[st->det3_k][6]=0; g_klog[st->det3_k][7]=0; }\n    /* Absolute gate on L_m > -70.0 LKFS, active from det3_k >= 4 */"
).replace(
    "        if (wg > 1e-9) {",
    "        if (st->det3_k < 512) { g_klog[st->det3_k][2]=cdf; g_klog[st->det3_k][3]=tau; g_klog[st->det3_k][6]=(double)b_min*0.1-70.0; g_klog[st->det3_k][7]=Wtot; }\n        if (wg > 1e-9) {"
).replace(
    "            if (st->det3_k >= 5) {\n                st->L_det3 = st->L_d3_track;\n            }",
    "            if (st->det3_k >= 5) {\n                st->L_det3 = st->L_d3_track;\n            }\n            if (st->det3_k < 512) { g_klog[st->det3_k][4]=st->L_I; g_klog[st->det3_k][5]=st->L_d3_track; }"
) + """
void get_klog(int k, double *out8) {
    if (k >= 0 && k < 512) memcpy(out8, g_klog[k], 8 * sizeof(double));
}
"""
c_path = SCRATCH / "p198_klog.c"
so_path = SCRATCH / "libp198_klog.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [
    ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.get_klog.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double)]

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

def dump_k(name, xin, ref, k_lo, k_hi):
    nf = len(xin) // 2
    out = array.array("f", [0.0]) * (2 * nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, -18.0, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(xin)).from_buffer(xin), (ctypes.c_float*len(out)).from_buffer(out), nf, 512)
    lib.norm_destroy(st)
    print(f"\n=== {name} k={k_lo}..{k_hi} ===")
    buf = (ctypes.c_double * 8)()
    for k in range(k_lo, k_hi+1):
        lib.get_klog(k, buf)
        Lm, Lg, cdf, tau, LI, d3, gth, Wtot = list(buf)
        b = k * 8
        if (b+1)*512 > nf: break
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
        print(f"  k={k:3d} (b={b:4d}): Lo={Lo_s} err={err_s} | Lm={Lm:7.2f} Lg={Lg:6.2f} gth={gth:6.1f} cdf={cdf:5.3f} tau={tau:4.2f} W={Wtot:5.1f} | LI={LI:7.3f} d3={d3:7.3f}")

# 1. step_transients k=44..56
d = oracle.CAPTURES_DIR / "step_transients_v100_Poff"
dump_k("step_transients", oracle.read_f32(d/"00_in.f32"), oracle.read_f32(d/"01_Norm.f32"), 44, 56)

# 2. system_sounds k=90..130
d = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
dump_k("system_sounds", oracle.read_f32(d/"00_in.f32"), oracle.read_f32(d/"01_Norm.f32"), 90, 128)

# 3. stepped_pink k=134..155
d = oracle.CAPTURES_DIR / "stepped_pink_v100_Poff"
dump_k("stepped_pink", oracle.read_f32(d/"00_in.f32"), oracle.read_f32(d/"01_Norm.f32"), 134, 152)

# 4. speech k=46..66
d = oracle.CAPTURES_DIR / "speech_v100_Poff"
dump_k("speech", oracle.read_f32(d/"00_in.f32"), oracle.read_f32(d/"01_Norm.f32"), 46, 66)
