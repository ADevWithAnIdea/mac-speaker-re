import array, ctypes, math, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
src = open(f"{SCR}/p160_b3.c").read()

# Replace L_up_cap clamping with EXACT binary unlock: if (L_I > L_d3_track && L_fast - 2.0 >= L_I) L_d3_track = L_I;
# Test BOTH at 512-start AND inside step_4096 (and also check L_fast - 2.0 >= L_d3_track vs >= L_I!)
src2 = src.replace(
    """                if (sample_idx > 0ULL && (upcap_mode == 0 || upcap_mode == 2)) {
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
                }""",
    """                if (sample_idx > 0ULL && upcap_mode == 5) {
                    double L_fast = 10.0 * log10(p_fast > 1e-18 ? (double)p_fast : 1e-18);
                    if (det3_k >= out_min_k && L_I > L_d3_track && (L_fast - 2.0) >= L_I) {
                        L_d3_track = L_I;
                        L_det3 = L_d3_track;
                    }
                } else if (sample_idx > 0ULL && upcap_mode == 6) {
                    /* Evaluate at 64-sample or 512-end? Here test L_fast - 2.0 >= L_I at 512-start AND 4096 */
                    double L_fast = 10.0 * log10(p_fast > 1e-18 ? (double)p_fast : 1e-18);
                    if (L_I > L_d3_track && (L_fast - 2.0) >= L_I) {
                        L_d3_track = L_I;
                        if (det3_k >= out_min_k) L_det3 = L_d3_track;
                    }
                }"""
).replace(
    """                        double p4_now = 0.0;
                        for (int j = 0; j < 8; j++) p4_now += p512_ring[(p512_idx - 1 - j) & 255];
                        p4_now *= 0.125;
                        double L_up_cap = 10.0 * log10(p4_now > 1e-18 ? p4_now : 1e-18) - 2.0;
                        if (L_I > L_d3_track && L_up_cap > L_d3_track) {
                            L_d3_track = (L_I < L_up_cap) ? L_I : L_up_cap;
                        } else if (L_I < L_d3_track) {
                            L_d3_track = L_I;
                        }""",
    """                        double L_fast = 10.0 * log10(p_fast > 1e-18 ? (double)p_fast : 1e-18);
                        if (L_I > L_d3_track) {
                            if ((L_fast - 2.0) >= L_I) L_d3_track = L_I;
                        } else if (L_I < L_d3_track) {
                            L_d3_track = L_I;
                        }"""
)

open(f"{SCR}/p163_b3.c", "w").write(src2)
subprocess.check_call([
    "clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm",
    f"{SCR}/p163_b3.c", "-o", f"{SCR}/p163_b3.dylib"
])
lib = ctypes.CDLL(f"{SCR}/p163_b3.dylib")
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

def run_cfg(label, spg=2, uc=5, Wi=11.72, eb1=0, act=3):
    snrs = []
    for c in CLIPS:
        x, ref = data[c]
        y = array.array("f", [0.0]*len(x))
        lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                    -18.0, 26, 75, 4, 5, Wi, 1.30, 3.40, 5.0, 2.0, 20.0, 1, eb1, act, 0, 1, 1, 0, spg, uc)
        snrs.append(snr_db(y, ref))
    print(f"  {label:38s} | " + " ".join(f"{s:6.2f}" for s in snrs) + f" | mean={sum(snrs)/5:6.2f}")

print("  config                                 | sys_sn speech  music stp_tr stp_pk | mean")
print("  ---------------------------------------+------------------------------------+-----------")
run_cfg("binary_unlock spg=0 uc=5 W=11.72", spg=0, uc=5)
run_cfg("binary_unlock spg=1 uc=5 W=11.72", spg=1, uc=5)
run_cfg("binary_unlock spg=2 uc=5 W=11.72", spg=2, uc=5)
run_cfg("binary_unlock spg=2 uc=6 W=11.72", spg=2, uc=6)
run_cfg("binary_unlock spg=2 uc=5 W=12.00", spg=2, uc=5, Wi=12.0)
run_cfg("binary_unlock spg=2 uc=5 W=11.72 eb1=1", spg=2, uc=5, eb1=1)
