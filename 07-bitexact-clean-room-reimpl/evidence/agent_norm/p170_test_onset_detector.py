import array, ctypes, math, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
src = open(f"{SCR}/p163_b3.c").read()

# Replace old sil_cnt/act_cnt pause-to-quiet detector with the EXACT 6-line onset detector!
src2 = src.replace(
    "    int sil_cnt = 0, act_cnt = 0, was_sil = 0;\n    double min_gap_L = 0.0;",
    "    double onset_L_min = -120.0, onset_L_prev = -120.0;\n    int onset_armed = 0;"
).replace(
    """                double L_cur = L_det1;
                if (L_det2 > L_cur) L_cur = L_det2;
                if (L_det3 > L_cur) L_cur = L_det3;
                double L_blk = 10.0 * log10(p512 > 1e-18 ? p512 : 1e-18) - 0.691;
                int in_gap = (gap_mode == 0) ? (L_blk < L_cur - 25.0)
                                             : (L_blk < L_cur - 25.0 && L_blk < -52.0);
                if (in_gap && !(was_sil && L_blk > min_gap_L + 3.0 && L_blk > L_cur - 38.0)) {
                    sil_cnt++; act_cnt = 0;
                    if (sil_cnt == 1 || L_blk < min_gap_L) min_gap_L = L_blk;
                    if (sil_cnt >= 17) was_sil = 1;
                } else {
                    if (was_sil && L_blk > L_cur - 38.0 && L_blk > -70.0) {
                        act_cnt++;
                        if (act_cnt == gap_act_req) {
                            if (L_blk < L_cur - 10.0) {
                                const double drop = 1.5;
                                L_d3_track -= drop;
                                L_I -= drop;
                                if (L_det3 > -100.0) L_det3 = L_d3_track;
                                if (gap_drop_b12) {
                                    if (L_det1 > L_d3_track) L_det1 = L_d3_track;
                                    if (L_det2 > L_d3_track) L_det2 = L_d3_track;
                                }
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
                            was_sil = 0; sil_cnt = 0; act_cnt = 0;
                        }
                    } else if (!in_gap) {
                        was_sil = 0; sil_cnt = 0; act_cnt = 0;
                    }
                }""",
    """                /* Exact 6-line onset detector moved to (sample_idx & 511) == 0 */"""
).replace(
    """                if (sample_idx > 0ULL && upcap_mode == 5) {
                    double L_fast = 10.0 * log10(p_fast > 1e-18 ? (double)p_fast : 1e-18);
                    if (det3_k >= out_min_k && L_I > L_d3_track && (L_fast - 2.0) >= L_I) {
                        L_d3_track = L_I;
                        L_det3 = L_d3_track;
                    }
                }""",
    """                if (sample_idx > 0ULL) {
                    double L_fast = 10.0 * log10(p_fast > 1e-12 ? (double)p_fast : 1e-12);
                    if (upcap_mode == 5 && det3_k >= out_min_k && L_I > L_d3_track && (L_fast - 2.0) >= L_I) {
                        L_d3_track = L_I;
                        L_det3 = L_d3_track;
                    }
                    /* Exact 6-line quiet-onset -1.5 dB detector */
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
                    onset_L_prev = L_fast;
                }"""
)

open(f"{SCR}/p170_onset.c", "w").write(src2)
subprocess.check_call([
    "clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm",
    f"{SCR}/p170_onset.c", "-o", f"{SCR}/p170_onset.dylib"
])
lib = ctypes.CDLL(f"{SCR}/p170_onset.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int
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

def run_cfg(label, spg=0, Wi=11.72, rth=60, sth=0, lref=0, eb1=0):
    snrs = []
    for c in CLIPS:
        x, ref = data[c]
        y = array.array("f", [0.0]*len(x))
        lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                    -18.0, 26, 75, 4, 5, Wi, 1.30, 3.40, 5.0, 2.0, 20.0, 1, eb1, rth, lref, sth, 1, 0, spg, 5)
        snrs.append(snr_db(y, ref))
    print(f"  {label:38s} | " + " ".join(f"{s:6.2f}" for s in snrs) + f" | mean={sum(snrs)/5:6.2f}")

print("  config                                 | sys_sn speech  music stp_tr stp_pk | mean")
print("  ---------------------------------------+------------------------------------+-----------")
run_cfg("onset spg=0 r=6.0 s=1.00 Lref=Ld3", spg=0, rth=60, sth=0, lref=0)
run_cfg("onset spg=1 r=6.0 s=1.00 Lref=Ld3", spg=1, rth=60, sth=0, lref=0)
run_cfg("onset spg=2 r=6.0 s=1.00 Lref=Ld3", spg=2, rth=60, sth=0, lref=0)
run_cfg("onset spg=0 r=6.0 s=1.00 Lref=LI",  spg=0, rth=60, sth=0, lref=1)
run_cfg("onset spg=0 r=5.8 s=1.00 Lref=Ld3", spg=0, rth=58, sth=0, lref=0)
run_cfg("onset spg=0 r=6.0 s=0.95 Lref=Ld3", spg=0, rth=60, sth=1, lref=0)
run_cfg("onset spg=0 r=6.0 s=1.05 Lref=Ld3", spg=0, rth=60, sth=2, lref=0)
run_cfg("onset spg=0 r=6.0 s=1.00 W=12.0",   spg=0, rth=60, sth=0, Wi=12.0)
run_cfg("onset spg=0 r=6.0 s=1.00 eb1=1",    spg=0, rth=60, sth=0, eb1=1)
