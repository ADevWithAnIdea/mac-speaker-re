import array, ctypes, math, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
c_src = Path("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/stage01_norm.c").read_text()

# Test hybrid: 512-samp site binary (L_fast - 2.0 >= L_I), 4096-samp site mean48 clamped!
# Also log music_synth k=90..104 and system_sounds k=33..38, 118..134!
c_mod = c_src.replace(
    "    float p_fast;",
    "    float p_fast;\n    double pf_win[48];\n    int pf_wpos;"
).replace(
    "    st->p_fast = pf_init;",
    "    st->p_fast = pf_init;\n    for (int j=0;j<48;j++) st->pf_win[j] = pf_init;\n    st->pf_wpos = 0;"
).replace(
    "                st->p_fast = pf_buf[i];",
    "                st->p_fast = pf_buf[i];\n                st->pf_win[st->pf_wpos] = (double)pf_buf[i];\n                st->pf_wpos = (st->pf_wpos + 1) % 48;"
).replace(
    "#define DET3_HIST_BINS  701 /* -70.0 .. 0.0 LKFS in 0.1 dB bins */",
    """#define DET3_HIST_BINS  701
static double g_scale = 10.01, g_R0 = 1.27, g_R1 = 3.18, g_ws = 0.960;
static int g_m48 = 1;
static double g_log[200][8]; /* Lm, Lg, LI, d3, Lfast, Lref48, det2, tau */
static int my_l2bin(double L) {
    int b = 700 + (int)llround(L * g_scale);
    if (b < 0) return 0;
    if (b >= DET3_HIST_BINS) return DET3_HIST_BINS - 1;
    return b;
}"""
).replace(
    "    st->hist_w[det3_l2bin(st->exp_reset_lkfs)] = 1.0 / dt4k; /* W_init = 1.0 s / (4096/sr) = 11.71875 */",
    "    st->hist_w[my_l2bin(st->exp_reset_lkfs)] = (1.0 / dt4k) * g_ws;"
).replace(
    """        int b_min = det3_l2bin(L_gate_ref - 20.0);
        int b_I = det3_l2bin(st->L_I);
        double Wtot = 0.0, Wle = 0.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            Wtot += st->hist_w[j];
            if (j <= b_I) Wle += st->hist_w[j];
        }
        double cdf = (Wtot > 1e-12) ? (Wle / Wtot) : 0.0;
        double tau = 5.0;
        if (cdf >= 0.9999) {
            tau = 2.0;
        } else {
            double R = cdf / (1.0 - cdf);
            if (R >= 3.35) {
                tau = 2.0;
            } else if (R > 1.25) {
                tau = 5.0 - 3.0 * (R - 1.25) / (3.35 - 1.25);
            }
        }
        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[det3_l2bin(L_m)] += 1.0;""",
    """        int b_min = my_l2bin(L_gate_ref - 20.0);
        int b_m = my_l2bin(L_m);
        int b_I = my_l2bin(st->L_I);
        double Wlt = 0.0, Wgt = 0.0;
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (j < b_I) Wlt += st->hist_w[j];
            else if (j > b_I) Wgt += st->hist_w[j];
        }
        double tau = 5.0;
        if (Wgt > 1e-12) {
            double R = Wlt / Wgt;
            if (R >= g_R1) tau = 2.0;
            else if (R > g_R0) tau = 5.0 - 3.0 * (R - g_R0) / (g_R1 - g_R0);
        }
        double dec = exp(-dt4k / tau);
        for (int j = 0; j < DET3_HIST_BINS; j++) {
            if (st->hist_w[j] > 0.0) st->hist_w[j] *= dec;
        }
        st->hist_w[b_m] += 1.0;"""
).replace(
    """            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            if (st->L_I > st->L_d3_track) {
                if ((L_fast - 2.0) >= st->L_I) {
                    st->L_d3_track = st->L_I;
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }
            if (st->det3_k >= 5) {
                st->L_det3 = st->L_d3_track;
            }""",
    """            double L_fast = 10.0 * log10((double)st->p_fast > 1e-18 ? (double)st->p_fast : 1e-18);
            double s48 = 0.0; for (int j = 0; j < 48; j++) s48 += st->pf_win[j];
            double L_r48 = 10.0 * log10((s48 / 48.0) > 1e-18 ? (s48 / 48.0) : 1e-18);
            double L_ref = g_m48 ? L_r48 : L_fast;
            if (st->L_I > st->L_d3_track) {
                if ((L_ref - 2.0) > st->L_d3_track) {
                    st->L_d3_track = (st->L_I < (L_ref - 2.0)) ? st->L_I : (L_ref - 2.0);
                }
            } else if (st->L_I < st->L_d3_track) {
                st->L_d3_track = st->L_I;
            }
            if (st->det3_k >= 5) {
                st->L_det3 = st->L_d3_track;
            }
            if (st->det3_k < 200) {
                g_log[st->det3_k][0]=L_m; g_log[st->det3_k][1]=L_gate_ref;
                g_log[st->det3_k][2]=st->L_I; g_log[st->det3_k][3]=st->L_d3_track;
                g_log[st->det3_k][4]=L_fast; g_log[st->det3_k][5]=L_r48;
                g_log[st->det3_k][6]=st->L_det2; g_log[st->det3_k][7]=tau;
            }"""
) + """
void set_p271(int m48, double ws) { g_m48=m48; g_ws=ws; memset(g_log, 0, sizeof(g_log)); }
void get_p271(int k, double *o8) { if (k>=0 && k<200) memcpy(o8, g_log[k], 8*sizeof(double)); }
"""
c_path = SCRATCH / "p271_test.c"; so_path = SCRATCH / "libp271_test.dylib"
c_path.write_text(c_mod)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_path), "-framework", "Accelerate", "-lm", "-o", str(so_path)], check=True)
lib = ctypes.CDLL(str(so_path))
lib.norm_create.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
lib.norm_create.restype = ctypes.c_void_p
lib.norm_destroy.argtypes = [ctypes.c_void_p]
lib.norm_process_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]
lib.set_p271.argtypes = [ctypes.c_int, ctypes.c_double]
lib.get_p271.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_double)]

def run_m(x, bs=512, p28=-18.0):
    nf = len(x)//2; out = array.array("f", [0.0])*(2*nf)
    st = lib.norm_create(48000.0, 1, 1, 1, 80.0, -12.0, 8.0, 9.0, 10.0, p28, 3.0, 0.0, 0.0, 0)
    lib.norm_process_interleaved(st, (ctypes.c_float*len(x)).from_buffer(x), (ctypes.c_float*len(out)).from_buffer(out), nf, bs)
    lib.norm_destroy(st)
    return out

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

SR = 48000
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

print("=== 1. HYBRID (512-samp binary, 4096-samp mean48 clamped) ===")
for m48 in (0, 1):
    for ws in (0.960, 0.966):
        lib.set_p271(m48, ws)
        snrs = [oracle.compare_f32(ref, run_m(xin, 512))["snr_db"] for _, xin, ref in loaded]
        sd = oracle.compare_f32(y_sd, run_m(x_sd, 512))["snr_db"]
        rg = oracle.compare_f32(y_rg, run_m(x_rg, 512))["snr_db"]
        up = oracle.compare_f32(y_up, run_m(x_up, 512, -28.0))["snr_db"]
        l3 = oracle.compare_f32(y_3l, run_m(x_3l, 512, -14.0))["snr_db"]
        print(f"  m48={m48} ws={ws:.3f} | mean={sum(snrs)/5:5.2f} | " + " ".join(f"{s:5.2f}" for s in snrs) + f" | sd={sd:5.2f} rg={rg:5.2f} up={up:5.2f} 3l={l3:5.2f}")

print("\n=== 2. INSPECT music_synth k=92..106 (87% OF ALL ERROR!) ===")
xin, ref = loaded[2][1], loaded[2][2]
lib.set_p271(1, 0.960)
pred = run_m(xin, 512)
buf = (ctypes.c_double*8)()
print("  k  |   Lo      Lp    (err)   |  Lm     LI      d3     Lf-2   det2   tau")
for k in range(92, 106):
    lib.get_p271(k, buf)
    Lm, Lg, LI, d3, Lf, Lr48, d2, tau = list(buf)
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(xin[2*(j-144)]**2+xin[2*(j-144)+1]**2 for j in range(i0,i1))
    Lo = inv_bs(10*math.log10(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(pred[2*j]**2+pred[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f" {k:3d} | {Lo:7.3f} {Lp:7.3f}({Lp-Lo:+.4f}) | {Lm:6.2f} {LI:7.3f} {d3:7.3f} {Lf-2:6.2f} {d2:6.2f} {tau:4.2f}")

print("\n=== 3. INSPECT system_sounds k=127..136 ===")
xin, ref = loaded[0][1], loaded[0][2]
lib.set_p271(1, 0.960)
pred = run_m(xin, 512)
for k in range(127, 136):
    lib.get_p271(k, buf)
    Lm, Lg, LI, d3, Lf, Lr48, d2, tau = list(buf)
    b = k*8; i0, i1 = b*512+256, b*512+512
    ei = sum(xin[2*(j-144)]**2+xin[2*(j-144)+1]**2 for j in range(i0,i1))
    if ei < 1e-12: print(f" {k:3d} | SILENT | Lm={Lm:6.2f} LI={LI:7.3f} d3={d3:7.3f} tau={tau:4.2f}"); continue
    Lo = inv_bs(10*math.log10(sum(ref[2*j]**2+ref[2*j+1]**2 for j in range(i0,i1))/ei))
    Lp = inv_bs(10*math.log10(sum(pred[2*j]**2+pred[2*j+1]**2 for j in range(i0,i1))/ei))
    print(f" {k:3d} | {Lo:7.3f} {Lp:7.3f}({Lp-Lo:+.4f}) | {Lm:6.2f} {LI:7.3f} {d3:7.3f} {Lf-2:6.2f} {d2:6.2f} {tau:4.2f}")
