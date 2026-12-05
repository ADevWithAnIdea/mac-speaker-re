import array, ctypes, math, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
src = open(f"{SCR}/p151_pgate_b3.c").read()

# Add flags: cdf_gated (0=ungated, 1=gated j>=b_min, 2=gated+tau5_if_Lm_gt_LI, 3=cdf_before_bI_strict)
# and pgate_freeze_sil (0=always update p_gate, 1=only when L_m>-70)
src2 = src.replace(
    "int gap_mode\n)",
    "int gap_mode, int cdf_mode, int pg_freeze\n)"
).replace(
    """                /* EXACT p_gate: 1.000 s 1-pole LPF on p_m, relative gate = -20.0 dB */
                p_gate = a_gate * p_gate + (1.0 - a_gate) * p_m;
                double L_gate_ref = 10.0 * log10(p_gate > 1e-18 ? p_gate : 1e-18) - 0.691;

                if (det3_k >= push_min_k && L_m > -70.0) {
                    /* Compute CDF(b_I) = sum_{j <= b_I} hist_w[j] / Wtot (over gated or ungated? test gated!) */
                    int b_min = (rel_gate_db > 0.0) ? l2bin(L_gate_ref - rel_gate_db) : 0;
                    double Wtot = 0.0, Wle = 0.0;
                    int b_I = l2bin(L_I);
                    for (int j = 0; j < HIST_BINS; j++) {
                        Wtot += hist_w[j];
                        if (j <= b_I) Wle += hist_w[j];
                    }
                    double cdf = (Wtot > 1e-12) ? (Wle / Wtot) : 0.0;
                    double tau = tau_slow;
                    if (cdf >= 0.9999) {
                        tau = tau_fast;
                    } else {
                        double R = cdf / (1.0 - cdf);
                        if (R >= r1) tau = tau_fast;
                        else if (R > r0) tau = tau_slow - (tau_slow - tau_fast) * (R - r0) / (r1 - r0);
                    }""",
    """                if (!pg_freeze || L_m > -70.0) {
                    p_gate = a_gate * p_gate + (1.0 - a_gate) * p_m;
                }
                double L_gate_ref = 10.0 * log10(p_gate > 1e-18 ? p_gate : 1e-18) - 0.691;

                if (det3_k >= push_min_k && L_m > -70.0) {
                    int b_min = (rel_gate_db > 0.0) ? l2bin(L_gate_ref - rel_gate_db) : 0;
                    double Wtot = 0.0, Wle = 0.0;
                    int b_I = l2bin(L_I);
                    int j0 = (cdf_mode == 0) ? 0 : b_min;
                    for (int j = j0; j < HIST_BINS; j++) {
                        Wtot += hist_w[j];
                        if (cdf_mode == 3) { if (j < b_I) Wle += hist_w[j]; }
                        else { if (j <= b_I) Wle += hist_w[j]; }
                    }
                    double cdf = (Wtot > 1e-12) ? (Wle / Wtot) : 0.0;
                    double tau = tau_slow;
                    if (cdf_mode == 2 && L_m > L_I) {
                        tau = tau_slow;
                    } else if (cdf >= 0.9999) {
                        tau = tau_fast;
                    } else {
                        double R = cdf / (1.0 - cdf);
                        if (R >= r1) tau = tau_fast;
                        else if (R > r0) tau = tau_slow - (tau_slow - tau_fast) * (R - r0) / (r1 - r0);
                    }"""
)
open(f"{SCR}/p154_b3.c", "w").write(src2)
subprocess.check_call([
    "clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm",
    f"{SCR}/p154_b3.c", "-o", f"{SCR}/p154_b3.dylib"
])
lib = ctypes.CDLL(f"{SCR}/p154_b3.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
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

def run_cfg(label, Wi=11.72, cdf_m=1, pg_f=0, act=3, gm=1, pg0=1, eb1=0):
    snrs = []
    for c in CLIPS:
        x, ref = data[c]
        y = array.array("f", [0.0]*len(x))
        lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                    -18.0, 26, 75, 4, 5, Wi, 1.30, 3.40, 5.0, 2.0, 20.0, pg0, eb1, act, 0, gm, cdf_m, pg_f)
        snrs.append(snr_db(y, ref))
    print(f"  {label:38s} | " + " ".join(f"{s:6.2f}" for s in snrs) + f" | mean={sum(snrs)/5:6.2f}")

print("  config                                 | sys_sn speech  music stp_tr stp_pk | mean")
print("  ---------------------------------------+------------------------------------+-----------")
run_cfg("cdf=0(ungated) pg_f=0 W=11.72", cdf_m=0, pg_f=0)
run_cfg("cdf=1(gated)   pg_f=0 W=11.72", cdf_m=1, pg_f=0)
run_cfg("cdf=2(g+up5)   pg_f=0 W=11.72", cdf_m=2, pg_f=0)
run_cfg("cdf=3(g+lt)    pg_f=0 W=11.72", cdf_m=3, pg_f=0)
run_cfg("cdf=1(gated)   pg_f=1 W=11.72", cdf_m=1, pg_f=1)
run_cfg("cdf=2(g+up5)   pg_f=1 W=11.72", cdf_m=2, pg_f=1)
run_cfg("cdf=1(gated)   pg_f=0 W=11.00", Wi=11.0, cdf_m=1, pg_f=0)
run_cfg("cdf=1(gated)   pg_f=0 W=12.00", Wi=12.0, cdf_m=1, pg_f=0)
run_cfg("cdf=1(gated)   pg_f=0 W=13.00", Wi=13.0, cdf_m=1, pg_f=0)
run_cfg("cdf=1(gated)   pg_f=0 W=14.00", Wi=14.0, cdf_m=1, pg_f=0)
run_cfg("cdf=1(gated)   pg_f=0 W=15.00", Wi=15.0, cdf_m=1, pg_f=0)
run_cfg("cdf=1(gated)   pg_f=1 W=12.00", Wi=12.0, cdf_m=1, pg_f=1)
run_cfg("cdf=1(gated)   pg_f=1 W=13.00", Wi=13.0, cdf_m=1, pg_f=1)
