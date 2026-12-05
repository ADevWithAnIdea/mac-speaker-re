import array, ctypes, math, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
src = open(f"{SCR}/p170_onset.c").read()

# 1. Move onset detector to END of 512-block (inside acc512_cnt == 512) and test!
# 2. Add optional trace buffer (L_d1, L_d2, L_d3, L_I)
src2 = src.replace(
    "int shift_pgate, int upcap_mode\n)",
    "int shift_pgate, int upcap_mode, double *tr\n)"
).replace(
    """                    /* Exact 6-line quiet-onset -1.5 dB detector */
                    if (L_fast < onset_L_min) onset_L_min = L_fast;
                    double rise_from_min = L_fast - onset_L_min;
                    double slope = L_fast - onset_L_prev;
                    double slope_th = (gap_mode == 0) ? 1.0 : ((gap_mode == 1) ? 0.95 : 1.05);
                    double rise_th  = (gap_act_req == 60) ? 6.0 : ((gap_act_req == 58) ? 5.8 : 6.2);
                    if (rise_from_min > rise_th) onset_armed = 1;
                    if (onset_armed && slope < slope_th) {
                        double L_ref = (gap_drop_b12 == 0) ? L_d3_track : L_I;
                        if (L_fast > -70.0 && L_fast < L_ref - 8.0) {
                            const double drop = 1.5;
                            L_d3_track -= drop;
                            L_I -= drop;
                            L_det3 = L_d3_track;
                            double new_w[HIST_BINS];
                            memset(new_w, 0, sizeof(new_w));
                            for (int j = 0; j < HIST_BINS; j++) {
                                if (hist_w[j] > 0.0) {
                                    int nj = j - 15;
                                    if (nj < 0) nj = 0;
                                    new_w[nj] += hist_w[j];
                                }
                            }
                            memcpy(hist_w, new_w, sizeof(new_w));
                            if (shift_pgate == 1) p_gate *= pow(10.0, -drop / 10.0);
                            else if (shift_pgate == 2) p_gate = 0.0;
                        }
                        onset_L_min = L_fast;
                        onset_armed = 0;
                    }
                    onset_L_prev = L_fast;""",
    """                    /* onset detector moved to acc512_cnt == 512 */"""
).replace(
    "                /* Exact 6-line onset detector moved to (sample_idx & 511) == 0 */",
    """                {
                    double L_fast = 10.0 * log10(p_fast > 1e-12 ? (double)p_fast : 1e-12);
                    if (L_fast < onset_L_min) onset_L_min = L_fast;
                    double rise_from_min = L_fast - onset_L_min;
                    double slope = L_fast - onset_L_prev;
                    double slope_th = (gap_mode == 0) ? 1.0 : ((gap_mode == 1) ? 0.90 : 1.10);
                    double rise_th  = (gap_act_req == 60) ? 6.0 : ((gap_act_req == 58) ? 5.8 : 6.2);
                    if (rise_from_min > rise_th) onset_armed = 1;
                    if (onset_armed && slope < slope_th) {
                        double L_ref = (gap_drop_b12 == 0) ? L_d3_track : L_I;
                        if (L_fast > -70.0 && L_fast < L_ref - 8.0) {
                            const double drop = 1.5;
                            L_d3_track -= drop;
                            L_I -= drop;
                            L_det3 = L_d3_track;
                            double new_w[HIST_BINS];
                            memset(new_w, 0, sizeof(new_w));
                            for (int j = 0; j < HIST_BINS; j++) {
                                if (hist_w[j] > 0.0) {
                                    int nj = j - 15;
                                    if (nj < 0) nj = 0;
                                    new_w[nj] += hist_w[j];
                                }
                            }
                            memcpy(hist_w, new_w, sizeof(new_w));
                            if (shift_pgate == 1) p_gate *= pow(10.0, -drop / 10.0);
                            else if (shift_pgate == 2) p_gate = 0.0;
                        }
                        onset_L_min = L_fast;
                        onset_armed = 0;
                    }
                    onset_L_prev = L_fast;
                }"""
).replace(
    "        float u = (float)pow(10.0, eval_bspline_curve(L_eff) / 20.0);",
    """        if (tr) {
            size_t b = pos / 512;
            tr[b*4+0] = L_det1; tr[b*4+1] = L_det2; tr[b*4+2] = L_det3; tr[b*4+3] = L_I;
        }
        float u = (float)pow(10.0, eval_bspline_curve(L_eff) / 20.0);"""
)

open(f"{SCR}/p174_b3.c", "w").write(src2)
subprocess.check_call([
    "clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm",
    f"{SCR}/p174_b3.c", "-o", f"{SCR}/p174_b3.dylib"
])
lib = ctypes.CDLL(f"{SCR}/p174_b3.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p
]

def snr_db(y, ref):
    num = den = 0.0
    for a, b in zip(y, ref):
        num += b * b; d = a - b; den += d * d
    return 10.0 * math.log10(num / max(den, 1e-30))

CLIPS = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {}
for c in CLIPS:
    x = array.array("f"); x.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "00_in.f32").read_bytes())
    r = array.array("f"); r.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "01_Norm.f32").read_bytes())
    data[c] = (x, r)

print("=== 5-track SNR with onset detector at END of 512-block ===")
for sth_name, sth in [("s=1.00", 0), ("s=0.90", 1), ("s=1.10", 2)]:
    snrs = []
    for c in CLIPS:
        x, ref = data[c]
        y = array.array("f", [0.0]*len(x))
        lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                    -18.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 60, 0, sth, 1, 0, 0, 5, 0)
        snrs.append(snr_db(y, ref))
    print(f"  end512 {sth_name:8s} | " + " ".join(f"{s:6.2f}" for s in snrs) + f" | mean={sum(snrs)/5:6.2f}")

# Inspect music_synth b=528..564 trace (L_d1, L_d2, L_d3, L_I)!
def eval_d(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    def pwl(z):
        if z <= T - (M + U): return M
        if z <= T: return (-M / (M + U)) * (z - T)
        return (-(abs(T) - D) / abs(T)) * (z - T)
    u = (L - T) / 5.5; k = int(math.floor(u)); t = u - k
    w0 = ((1.0 - t)**3)/6.0; w1 = (3*t**3 - 6*t**2 + 4)/6.0
    w2 = (-3*t**3 + 3*t**2 + 3*t + 1)/6.0; w3 = (t**3)/6.0
    return w0*pwl(T+5.5*(k-1)) + w1*pwl(T+5.5*k) + w2*pwl(T+5.5*(k+1)) + w3*pwl(T+5.5*(k+2))
def inv_curve(g_db):
    lo, hi = -45.0, 10.0
    for _ in range(58):
        mid = 0.5*(lo+hi)
        if eval_d(mid) > g_db: lo = mid
        else: hi = mid
    return 0.5*(lo+hi)
def block_L(x, y, b):
    s0 = b * 512 + 256; s1 = (b + 1) * 512
    gs = [y[2*i] / x[2*(i-144)] for i in range(s0, s1) if i >= 144 and abs(x[2*(i-144)]) > 1e-6]
    if len(gs) < 8: return None
    gs.sort()
    g = gs[len(gs)//2]
    return inv_curve(20.0 * math.log10(g)) if g > 0 else None

xm, rm = data["music_synth"]
ym = array.array("f", [0.0]*len(xm))
tr = array.array("d", [0.0]*(((len(xm)//2)//512 + 1)*4))
lib.run_sim(xm.buffer_info()[0], ym.buffer_info()[0], len(xm)//2, 512,
            -18.0, 26, 75, 4, 5, 11.72, 1.30, 3.40, 5.0, 2.0, 20.0, 1, 0, 60, 0, 0, 1, 0, 0, 5, tr.buffer_info()[0])
print("\n=== music_synth b=528..564 trace (L_ora vs L_d1, L_d2, L_d3) ===")
for b in range(528, 565, 2):
    Lo = block_L(xm, rm, b); Ls = block_L(xm, ym, b)
    d1, d2, d3, li = tr[b*4:b*4+4]
    print(f"  b={b:3d}: L_ora={Lo:8.4f}  L_sim={Ls:8.4f} ({Ls-Lo:+.4f}) | d1={d1:8.4f} d2={d2:8.4f} d3={d3:8.4f}")
