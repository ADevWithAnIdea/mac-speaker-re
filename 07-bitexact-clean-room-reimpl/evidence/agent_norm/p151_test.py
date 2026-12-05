import array, ctypes, math, subprocess, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCR = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm"
subprocess.check_call([
    "clang", "-O2", "-fPIC", "-shared", "-framework", "Accelerate", "-lm",
    f"{SCR}/p151_pgate_b3.c", "-o", f"{SCR}/p151_pgate_b3.dylib"
])
lib = ctypes.CDLL(f"{SCR}/p151_pgate_b3.dylib")
lib.run_sim.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
]

def snr_db(y, ref):
    num = den = 0.0
    for a, b in zip(y, ref):
        num += b * b
        d = a - b
        den += d * d
    return 10.0 * math.log10(num / max(den, 1e-30))

CLIPS = ["system_sounds", "speech", "music_synth", "step_transients", "stepped_pink"]
data = {}
for c in CLIPS:
    x = array.array("f"); x.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "00_in.f32").read_bytes())
    r = array.array("f"); r.frombytes((oracle.CAPTURES_DIR / f"{c}_v100_Poff" / "01_Norm.f32").read_bytes())
    data[c] = (x, r)

def run_cfg(label, delay=26, win=75, pmin=4, omin=5, Wi=11.0, r0=1.30, r1=3.40, ts=5.0, tf=2.0, rg=20.0, pg0=0, eb1=0, act=3, gdb12=0, gm=1):
    snrs = []
    for c in CLIPS:
        x, ref = data[c]
        y = array.array("f", [0.0]*len(x))
        lib.run_sim(x.buffer_info()[0], y.buffer_info()[0], len(x)//2, 512,
                    -18.0, delay, win, pmin, omin, Wi, r0, r1, ts, tf, rg, pg0, eb1, act, gdb12, gm)
        snrs.append(snr_db(y, ref))
    mean = sum(snrs)/len(snrs)
    print(f"  {label:40s} | " + " ".join(f"{s:6.2f}" for s in snrs) + f" | mean={mean:6.2f}")

print("  config                                   | sys_sn speech  music stp_tr stp_pk | mean")
print("  -----------------------------------------+------------------------------------+-----------")
run_cfg("pg_init=L0, rg=20, W11, a3, gdb0, gm1")
run_cfg("pg_init=0,  rg=20, W11, a3, gdb0, gm1", pg0=1)
run_cfg("pg_init=L0, rg=20, W11, a5, gdb0, gm1", act=5)
run_cfg("pg_init=L0, rg=20, W11, a5, gdb1, gm1", act=5, gdb12=1)
run_cfg("pg_init=0,  rg=20, W11, a5, gdb0, gm1", pg0=1, act=5)
run_cfg("pg_init=0,  rg=20, W11, a3, gdb0, gm0", pg0=1, act=3, gm=0)
run_cfg("pg_init=L0, rg=20, W15, a5, gdb0, gm1", Wi=15.0, act=5)
run_cfg("pg_init=0,  rg=20, W15, a5, gdb0, gm1", pg0=1, Wi=15.0, act=5)
run_cfg("pg_init=L0, rg=20, W11, p4, o11, a5, g1", omin=11, act=5)
run_cfg("pg_init=L0, rg=20, W13, p4, o5, a5, g1", Wi=13.0, act=5)
run_cfg("pg_init=L0, rg=20, W11, p4, o5, e1, a5, g1", eb1=1, act=5)
run_cfg("pg_init=L0, rg=20, W11, p4, o5, a4, g1", act=4)
