import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Build instrumented harness to dump music_synth k=20..85 & B3 step-down k=1..35
c_mod = c_src.replace(
    "#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */",
    """#define DET3_HIST_BINS  701
static int g_tmode = 0; /* 0: R[1.25,3.35], 1: exact p209 table */
static int g_use_expf = 0;
static double g_log[256][10]; /* Lm, Lg, cdf_le, cdf_lt, cdf_gat, w_bi, Wtot, tau, LI, d3 */"""
).replace(
    """            if (R >= 3.35) {
                tau = 2.0;
            } else if (R > 1.25) {
                tau = 5.0 - 3.0 * (R - 1.25) / (3.35 - 1.25);
            }""",
    """            if (g_tmode == 0) {
                if (R >= 3.35) tau = 2.0;
                else if (R > 1.25) tau = 5.0 - 3.0 * (R - 1.25) / (3.35 - 1.25);
            } else {
                static const double cx[7] = {0.54, 0.55, 0.60, 0.65, 0.70, 0.75, 0.785};
                static const double ty[7] = {5.00, 4.96, 4.69, 4.30, 3.66, 2.83, 2.00};
                if (cdf >= cx[6]) tau = 2.0;
                else if (cdf <= cx[0]) tau = 5.0;
                else {
                    for (int m=0;m<6;m++) if (cdf >= cx[m] && cdf <= cx[m+1]) {
                        tau = ty[m] + (ty[m+1]-ty[m])*(cdf-cx[m])/(cx[m+1]-cx[m]);
                        break;
                    }
                }
            }"""
).replace(
    "        double dec = exp(-dt4k / tau);",
    """        if (st->det3_k < 256) {
            double Wlt=0, Wg=0, Wgl=0;
            for (int j=0;j<DET3_HIST_BINS;j++) {
                if (j < b_I) Wlt += st->hist_w[j];
                if (j >= b_min) { Wg += st->hist_w[j]; if (j <= b_I) Wgl += st->hist_w[j]; }
            }
            g_log[st->det3_k][0]=L_m; g_log[st->det3_k][1]=L_gate_ref;
            g_log[st->det3_k][2]=cdf; g_log[st->det3_k][3]=(Wtot>1e-12)?Wlt/Wtot:0;
            g_log[st->det3_k][4]=(Wg>1e-12)?Wgl/Wg:0; g_log[st->det3_k][5]=(Wtot>1e-12)?st->hist_w[b_I]/Wtot:0;
            g_log[st->det3_k][6]=Wtot; g_log[st->det3_k][7]=tau;
        }
        double dec = exp(-dt4k / tau);"""
).replace(
    "            if (st->det3_k >= 5) {\n                st->L_det3 = st->L_d3_track;\n            }",
    "            if (st->det3_k >= 5) {\n                st->L_det3 = st->L_d3_track;\n            }\n            if (st->det3_k < 256) { g_log[st->det3_k][8]=st->L_I; g_log[st->det3_k][9]=st->L_d3_track; }"
).replace(
    "float u = (float)(pow(10.0, gdb / 20.0) * st->output_gain_lin);",
    "float u = g_use_expf ? (expf((float)gdb * (float)(M_LN10 / 20.0)) * (float)st->output_gain_lin) : (float)(pow(10.0, gdb / 20.0) * st->output_gain_lin);"
).replace(
    "float g_init = (float)(pow(10.0, gdb_init / 20.0) * st->output_gain_lin);",
    "float g_init = g_use_expf ? (expf((float)gdb_init * (float)(M_LN10 / 20.0)) * (float)st->output_gain_lin) : (float)(pow(10.0, gdb_init / 20.0) * st->output_gain_lin);"
) + """
void set_p227(int tm, int use_expf) { g_tmode = tm; g_use_expf = use_expf; memset(g_log, 0, sizeof(g_log)); }
void get_p227(int k, double *o10) { if (k>=0 && k<256) memcpy(o10, g_log[k], 10*sizeof(double)); }
"""
c_path = SCRATCH / "p227_diag.c"
so_path = SCRATCH / "libp227_diag.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p227.argtypes = [ctypes.c_int, ctypes.c_int]
lib.get_p227.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double)]

def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out

SR = 48000; DC = 1.0/65536.0
print("=== 1. CHECK expf vs pow ON 80Hz / 1kHz / 4kHz ONSET & COLD RELEASE ===")
for use_expf in (0, 1):
    lib.set_p227(0, use_expf)
    parts = []
    for freq in (80.0, 1000.0, 4000.0):
        x = array.array("f", [0.0]*(2*4096))
        for i in range(4096): x[2*i] = math.sin(2*math.pi*freq*i/SR); x[2*i+1] = DC
        r = oracle.compare_f32(oracle.run_box("Norm", x, 2, block_size=512), run_m(x, 512))
        parts.append(f"{int(freq):4d}Hz={r['snr_db']:.2f}({r['max_ulp']}u)")
    print(f"  use_expf={use_expf}: " + " | ".join(parts))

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

print("\n=== 2. INSPECT music_synth k=20..82 WITH p209_tbl (tmode=1) ===")
d = oracle.CAPTURES_DIR / "music_synth_v100_Poff"
xin = oracle.read_f32(d/"00_in.f32"); ref = oracle.read_f32(d/"01_Norm.f32")
lib.set_p227(1, 0)
pred = run_m(xin, 512)
buf = (ctypes.c_double*10)()
print("  k   |   Lo    Lp   (err)  |   Lm   | cdf_le cdf_lt cdf_gt  w_bi  Wtot  tau")
for k in range(20, 82, 2):
    lib.get_p227(k, buf)
    Lm, Lg, cle, clt, cgt, wbi, Wt, tau, LI, d3 = list(buf)
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(xin[2*(j-144)]**2+xin[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(pred[2*j]**2+pred[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f" {k:3d}  | {Lo:7.3f} {Lp:7.3f}({Lp-Lo:+.3f}) | {Lm:6.2f} |  {cle:.3f}  {clt:.3f}  {cgt:.3f} {wbi:.3f} {Wt:5.1f} {tau:4.2f}")

print("\n=== 3. INSPECT B3 STEP-DOWN k=1..30 WITH p209_tbl (tmode=1) ===")
n_seg = 120 * 4096; a14 = 10.0**(-14.0/20.0); a34 = 10.0**(-34.0/20.0)
x_b3 = array.array("f", [0.0]*(2*2*n_seg))
for i in range(2*n_seg):
    s = math.sin(2.0*math.pi*1000.0*i/SR)*(a14 if i < n_seg else a34)
    x_b3[2*i] = s; x_b3[2*i+1] = s
yo = oracle.run_box("Norm", x_b3, 2, block_size=512)
lib.set_p227(1, 0)
yp = run_m(x_b3, 512)
print("  B3sd SNR (tmode=1):", oracle.compare_f32(yo, yp)["snr_db"])
for k in [4,5,6,7,8,9,10,11,12,13,14,15,16,18,20,22,24,25,26,30,120,150,180,210,235]:
    lib.get_p227(k, buf)
    Lm, Lg, cle, clt, cgt, wbi, Wt, tau, LI, d3 = list(buf)
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(x_b3[2*(j-144)]**2+x_b3[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(yo[2*j]**2+yo[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(yp[2*j]**2+yp[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f" {k:3d}  | Lo={Lo:7.3f} Lp={Lp:7.3f}({Lp-Lo:+.4f}) | Lm={Lm:6.2f} cle={cle:.3f} W={Wt:5.1f} tau={tau:4.2f} LI={LI:7.3f}")
