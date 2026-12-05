import array, ctypes, math, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
src = open(f"{SCR}/p154_b3.c").read()

# 1. HIST_BINS 801 -> 701 (clamp at 0.0 LKFS!)
src = src.replace("#define HIST_BINS 801 /* -70.0 .. +10.0 in 0.1 dB bins */",
                  "#define HIST_BINS 701 /* -70.0 .. 0.0 in 0.1 dB bins */")
# 2. Initialize L_det3 = L_init (instead of -120.0) so silence at t=0 holds L_init until -1.5 dB drop!
src = src.replace("double L_det3 = -120.0;", "double L_det3 = L_init;")
# 3. Move L_up_cap_512 to (sample_idx & 511) == 0 (START of block b, matching step_b2_512 & step_4096!)
#    and test both with and without 512-rate up_cap!
src = src.replace(
    """            if ((sample_idx & 511ULL) == 0ULL) {
                med_win[med_pos] = (double)p_fast;""",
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
                med_win[med_pos] = (double)p_fast;"""
).replace(
    """                double p_s8 = 0.0;
                for (int j = 0; j < 8; j++) p_s8 += p512_ring[(p512_idx - 1 - j) & 255];
                p_s8 *= 0.125;
                double L_up_cap_512 = 10.0 * log10(p_s8 > 1e-18 ? p_s8 : 1e-18) - 2.0;
                if (det3_k >= out_min_k && L_I > L_d3_track && L_up_cap_512 > L_d3_track) {
                    L_d3_track = (L_I < L_up_cap_512) ? L_I : L_up_cap_512;
                    L_det3 = L_d3_track;
                }""",
    """                /* L_up_cap_512 moved to (sample_idx & 511) == 0 */"""
)

open(f"{SCR}/p157_b3.c", "w").write(src)
subprocess.check_call([
    "clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm",
    f"{SCR}/p157_b3.c", "-o", f"{SCR}/p157_b3.dylib"
])
lib = ctypes.CDLL(f"{SCR}/p157_b3.dylib")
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

def run_cfg(label, Wi=11.72, act=3, gm=1, cdf_m=1, pg_f=0, eb1=0):
    snrs = []
    for c in CLIPS:
        x, ref = data[c]
        y = array.array("f", [0.0]*len(x))
        lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                    -18.0, 26, 75, 4, 5, Wi, 1.30, 3.40, 5.0, 2.0, 20.0, 1, eb1, act, 0, gm, cdf_m, pg_f)
        snrs.append(snr_db(y, ref))
    print(f"  {label:38s} | " + " ".join(f"{s:6.2f}" for s in snrs) + f" | mean={sum(snrs)/5:6.2f}")

print("  config                                 | sys_sn speech  music stp_tr stp_pk | mean")
print("  ---------------------------------------+------------------------------------+-----------")
run_cfg("p157 W=11.72 a3 g1", Wi=11.72, act=3)
run_cfg("p157 W=12.00 a3 g1", Wi=12.00, act=3)
run_cfg("p157 W=12.50 a3 g1", Wi=12.50, act=3)
run_cfg("p157 W=13.00 a3 g1", Wi=13.00, act=3)
run_cfg("p157 W=11.72 a4 g1", Wi=11.72, act=4)
run_cfg("p157 W=12.00 a4 g1", Wi=12.00, act=4)
run_cfg("p157 W=12.00 a5 g1", Wi=12.00, act=5)
run_cfg("p157 W=12.00 a3 g1 eb1=1", Wi=12.00, act=3, eb1=1)
