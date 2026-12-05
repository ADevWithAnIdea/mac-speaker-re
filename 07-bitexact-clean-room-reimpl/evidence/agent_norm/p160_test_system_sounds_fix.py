import array, ctypes, math, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
src = open(f"{SCR}/p157_b3.c").read()

# Add flags:
#   shift_pgate: 1 = p_gate *= 10^(-1.5/10) on -1.5 dB drop; 2 = p_gate = 0 on -1.5 dB drop
#   upcap_mode:  0 = p_s8 at 512-start (p157), 1 = p_s8 at 512-end (p154), 2 = p_fast at 512-start, 3 = p_fast at 512-end, 4 = 4096-only (no 512 upcap!)
src2 = src.replace(
    "int cdf_mode, int pg_freeze\n)",
    "int cdf_mode, int pg_freeze, int shift_pgate, int upcap_mode\n)"
).replace(
    """            if ((sample_idx & 511ULL) == 0ULL) {
                if (sample_idx > 0ULL) {
                    double p_s8 = 0.0;
                    for (int j = 0; j < 8; j++) p_s8 += p512_ring[(p512_idx - 1 - j) & 255];
                    p_s8 *= 0.125;
                    double L_up_cap_512 = 10.0 * log10(p_s8 > 1e-18 ? p_s8 : 1e-18) - 2.0;
                    if (det3_k >= out_min_k && L_I > L_d3_track && L_up_cap_512 > L_d3_track) {
                        L_d3_track = (L_I < L_up_cap_512) ? L_I : L_up_cap_512;
                        L_det3 = L_d3_track;
                    }
                }
                med_win[med_pos] = (double)p_fast;""",
    """            if ((sample_idx & 511ULL) == 0ULL) {
                if (sample_idx > 0ULL && (upcap_mode == 0 || upcap_mode == 2)) {
                    double p_uc = 0.0;
                    if (upcap_mode == 0) {
                        for (int j = 0; j < 8; j++) p_uc += p512_ring[(p512_idx - 1 - j) & 255];
                        p_uc *= 0.125;
                    } else {
                        p_uc = (double)p_fast;
                    }
                    double L_up_cap_512 = 10.0 * log10(p_uc > 1e-18 ? p_uc : 1e-18) - 2.0;
                    if (det3_k >= out_min_k && L_I > L_d3_track && L_up_cap_512 > L_d3_track) {
                        L_d3_track = (L_I < L_up_cap_512) ? L_I : L_up_cap_512;
                        L_det3 = L_d3_track;
                    }
                }
                med_win[med_pos] = (double)p_fast;"""
).replace(
    "                /* L_up_cap_512 moved to (sample_idx & 511) == 0 */",
    """                if (upcap_mode == 1 || upcap_mode == 3) {
                    double p_uc = 0.0;
                    if (upcap_mode == 1) {
                        for (int j = 0; j < 8; j++) p_uc += p512_ring[(p512_idx - 1 - j) & 255];
                        p_uc *= 0.125;
                    } else {
                        p_uc = (double)p_fast;
                    }
                    double L_up_cap_512 = 10.0 * log10(p_uc > 1e-18 ? p_uc : 1e-18) - 2.0;
                    if (det3_k >= out_min_k && L_I > L_d3_track && L_up_cap_512 > L_d3_track) {
                        L_d3_track = (L_I < L_up_cap_512) ? L_I : L_up_cap_512;
                        L_det3 = L_d3_track;
                    }
                }"""
).replace(
    "                                memcpy(hist_w, new_w, sizeof(new_w));",
    """                                memcpy(hist_w, new_w, sizeof(new_w));
                                if (shift_pgate == 1) p_gate *= pow(10.0, -drop / 10.0);
                                else if (shift_pgate == 2) p_gate = 0.0;"""
)

open(f"{SCR}/p160_b3.c", "w").write(src2)
subprocess.check_call([
    "clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm",
    f"{SCR}/p160_b3.c", "-o", f"{SCR}/p160_b3.dylib"
])
lib = ctypes.CDLL(f"{SCR}/p160_b3.dylib")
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

def run_cfg(label, spg=0, uc=0, Wi=11.72, rg=20.0):
    snrs = []
    for c in CLIPS:
        x, ref = data[c]
        y = array.array("f", [0.0]*len(x))
        lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                    -18.0, 26, 75, 4, 5, Wi, 1.30, 3.40, 5.0, 2.0, rg, 1, 0, 3, 0, 1, 1, 0, spg, uc)
        snrs.append(snr_db(y, ref))
    print(f"  {label:38s} | " + " ".join(f"{s:6.2f}" for s in snrs) + f" | mean={sum(snrs)/5:6.2f}")

print("  config                                 | sys_sn speech  music stp_tr stp_pk | mean")
print("  ---------------------------------------+------------------------------------+-----------")
run_cfg("spg=0 uc=0 (p157 base)", spg=0, uc=0)
run_cfg("spg=1(-1.5dB) uc=0", spg=1, uc=0)
run_cfg("spg=2(zero)   uc=0", spg=2, uc=0)
run_cfg("spg=0 uc=1 (p_s8 end)", spg=0, uc=1)
run_cfg("spg=0 uc=2 (p_fast start)", spg=0, uc=2)
run_cfg("spg=0 uc=3 (p_fast end)", spg=0, uc=3)
run_cfg("spg=0 uc=4 (4096 only)", spg=0, uc=4)
run_cfg("spg=1 uc=2 (p_fast start)", spg=1, uc=2)
run_cfg("spg=2 uc=2 (p_fast start)", spg=2, uc=2)
run_cfg("spg=2 uc=3 (p_fast end)", spg=2, uc=3)
run_cfg("spg=1 uc=3 (p_fast end)", spg=1, uc=3)
run_cfg("spg=1 uc=1 (p_s8 end)", spg=1, uc=1)
