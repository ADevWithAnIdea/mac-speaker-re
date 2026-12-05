import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000; dt4k = 4096.0/SR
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

print("=== 1. MEASURE EXACT UPPER CLAMP OF BRANCH 3 HISTOGRAM (L_in = -2, -1, 0, +1, +2, +4 dBFS) ===")
# Use -14(30) -> L_hi(60) -> -30(30), read Lo at k=95 (pure B3 after B1/B2 drop? Wait: at k=60, L_hi is steady, B2 is L_hi-5, B1 is L_hi-7.9, B3 rises to L_hi!)
# Even simpler: -10(40) -> L_hi(40) -> -24(40), read Lo at k=100 (after B1/B2 have dropped below B3!)
for L_hi in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0):
    a_m10 = 10.0**(-10.0/20.0); a_hi = 10.0**(L_hi/20.0); a_m24 = 10.0**(-24.0/20.0)
    x = array.array("f", [0.0]*(2*130*4096))
    for i in range(130*4096):
        k = i // 4096
        amp = a_m10 if k < 40 else (a_hi if k < 80 else a_m24)
        s = math.sin(2.0*math.pi*1000.0*i/SR)*amp
        x[2*i] = x[2*i+1] = s
    y = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 28, -10.0)])
    b = 115*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x[2*(j-144)]**2+x[2*(j-144)+1]**2 for j in range(i0,i1))
    er = sum(y[2*j]**2+y[2*j+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(er/ei))
    print(f"  L_hi={L_hi:+5.1f} dBFS (L_m≈{L_hi-0.021:+6.3f} LKFS) -> Lo(k=115) = {Lo:9.5f}")

print("\n=== 2. TEST CONTINUOUS hist_p CLAMPED AT L_max = 0.0 LKFS ON ALL 5 TRACKS + 4 SYNTHETICS ===")
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = (SCRATCH / "p251_test.c").read_text()
# Patch p251_test.c to clamp p_m at L_max = 0.0 LKFS (and also fix step_512_end + rise_clamp!)
c_src0 = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()
c_mod = (SCRATCH / "p251.py").read_text()
# Let's just patch p251_test.c directly!
c_fix = c_src.replace(
    "    double L_m = 10.0 * log10(p_m > 1e-18 ? p_m : 1e-18) - 0.691;",
    """    double L_m = 10.0 * log10(p_m > 1e-18 ? p_m : 1e-18) - 0.691;
    double p_m_clamp = p_m;
    const double p_max0 = pow(10.0, 0.691 / 10.0);
    if (p_m_clamp > p_max0) p_m_clamp = p_max0;"""
).replace(
    "st->rb_p[st->rb_cnt] = p_m;", "st->rb_p[st->rb_cnt] = p_m_clamp;"
).replace(
    "st->rb_p[511] = p_m;", "st->rb_p[511] = p_m_clamp;"
).replace(
    "st->hist_p[b_m] += p_m;", "st->hist_p[b_m] += p_m_clamp;"
).replace(
    """            double new_w[DET3_HIST_BINS];
            memset(new_w, 0, sizeof(new_w));
            for (int j = 0; j < DET3_HIST_BINS; j++) {
                if (st->hist_w[j] > 0.0) {
                    int nj = j - 15; /* 1.5 dB / 0.1 dB per bin */
                    if (nj < 0) nj = 0;
                    new_w[nj] += st->hist_w[j];
                }
            }
            memcpy(st->hist_w, new_w, sizeof(new_w));
            double sc = pow(10.0, -drop / 10.0);""",
    """            double sc = pow(10.0, -drop / 10.0);
            double new_w[DET3_HIST_BINS], new_p[DET3_HIST_BINS];
            memset(new_w, 0, sizeof(new_w)); memset(new_p, 0, sizeof(new_p));
            for (int j = 0; j < DET3_HIST_BINS; j++) {
                if (st->hist_w[j] > 0.0) {
                    int nj = j - 15;
                    if (nj < 0) nj = 0;
                    new_w[nj] += st->hist_w[j];
                    new_p[nj] += st->hist_p[j] * sc;
                }
            }
            memcpy(st->hist_w, new_w, sizeof(new_w));
            memcpy(st->hist_p, new_p, sizeof(new_p));
            for (int j = 0; j < st->rb_cnt; j++) { st->rb_L[j] -= drop; st->rb_p[j] *= sc; }"""
).replace(
    """            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }""",
    """            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) > st->L_d3_track) {
                    st->L_d3_track = (st->L_I < (L_fast - 2.0)) ? st->L_I : (L_fast - 2.0);
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }"""
)
c_path = SCRATCH / "p253_test.c"; so_path = SCRATCH / "libp253_test.dylib"
c_path.write_text(c_fix)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p251.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double]

def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out

tracks = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
loaded = [(t, oracle.read_f32(oracle.CAPTURES_DIR/f"{t}_v100_Poff/00_in.f32"),
              oracle.read_f32(oracle.CAPTURES_DIR/f"{t}_v100_Poff/01_Norm.f32")) for t in tracks]

n_seg = 120 * 4096; a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0); a54 = 10.0**(-54.0/20.0)
a28 = 10.0**(-28.0/20.0); a22 = 10.0**(-22.0/20.0); a20 = 10.0**(-20.0/20.0); a30 = 10.0**(-30.0/20.0)
x_sd = array.array("f", [0.0]*(2*2*n_seg)); x_rg = array.array("f", [0.0]*(2*2*n_seg))
x_up = array.array("f", [0.0]*(2*2*n_seg)); x_3l = array.array("f", [0.0]*(2*240*4096))
for i in range(2*n_seg):
    s = math.sin(2.0*math.pi*1000.0*i/SR)
    x_sd[2*i] = x_sd[2*i+1] = s * (a14 if i < n_seg else a34)
    x_rg[2*i] = x_rg[2*i+1] = s * (a14 if i < n_seg else a54)
    x_up[2*i] = x_up[2*i+1] = s * (a28 if i < n_seg else a22)
    k = i // 4096; x_3l[2*i] = x_3l[2*i+1] = s * (a14 if k < 96 else (a20 if k < 144 else a30))
y_sd = oracle.run_box("Norm", x_sd, 2, block_size=512)
y_rg = oracle.run_box("Norm", x_rg, 2, block_size=512)
y_up = oracle.run_box("Norm", x_up, 2, block_size=512, overrides=[("Norm", 28, -28.0)])
y_3l = oracle.run_box("Norm", x_3l, 2, block_size=512, overrides=[("Norm", 28, -14.0)])

tests = [
    ("0:old disc R[1.25,3.35]",       0, 0, 1.25, 3.35),
    ("1:hist_p   R[1.25,3.35]",       1, 0, 1.25, 3.35),
    ("1:hist_p   R[1.27,3.18]",       1, 0, 1.27, 3.18),
    ("2:ringbuf  R[1.25,3.35]",       2, 0, 1.25, 3.35),
    ("2:ringbuf  R[1.27,3.18]",       2, 0, 1.27, 3.18),
    ("5:hp(skip) R[1.27,3.18]",       5, 0, 1.27, 3.18),
    ("6:rb(skip) R[1.27,3.18]",       6, 0, 1.27, 3.18),
]
print(f"{'Mode':28s} | {'mean':>5s} | {'sys':>5s} {'spc':>5s} {'mus':>5s} {'str':>5s} {'spn':>5s} | {'sd':>5s} {'rg':>5s} {'up':>5s} {'3l':>5s}")
for lbl, hm, ts, r0, r1 in tests:
    lib.set_p251(hm, ts, r0, r1)
    snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
    sd = oracle.compare_f32(y_sd, run_m(x_sd, 512))["snr_db"]
    rg = oracle.compare_f32(y_rg, run_m(x_rg, 512))["snr_db"]
    up = oracle.compare_f32(y_up, run_m(x_up, 512, -28.0))["snr_db"]
    l3 = oracle.compare_f32(y_3l, run_m(x_3l, 512, -14.0))["snr_db"]
    print(f"{lbl:28s} | {sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs) + f" | {sd:5.2f} {rg:5.2f} {up:5.2f} {l3:5.2f}")
