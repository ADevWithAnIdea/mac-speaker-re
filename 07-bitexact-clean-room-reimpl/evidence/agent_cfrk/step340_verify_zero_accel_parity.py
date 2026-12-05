import array, ctypes, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
NATIVE_SO = "/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/libstage09.dylib"
ZERO_SO   = f"{SCRATCH}/libstage09_zero_accel.dylib"

def load_lib(path):
    lib = ctypes.CDLL(path)
    lib.cfrk_create.argtypes = [
        ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.cfrk_create.restype = ctypes.c_void_p
    lib.cfrk_destroy.argtypes = [ctypes.c_void_p]
    lib.cfrk_destroy.restype = None
    lib.cfrk_process_interleaved.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.cfrk_process_interleaved.restype = None
    return lib

def run_box_lib(lib, box_name, samples, block_size=512):
    p = oracle.get_box_params_by_name("AID37_general", box_name)
    st = lib.cfrk_create(
        48000.0,
        int(round(p["Enable limiter"])),
        int(round(p["Enable output saturation"])),
        int(round(p["Saturation oversampling mode"])),
        int(round(p["Saturation Flavor"])),
        int(round(p["TruePeak"])),
        float(p["Threshold"]),
        float(p["Max saturation"]),
        float(p["Lookahead"]),
        float(p["FastGainReleaseTime"]),
        float(p["DeEsser frequency"]),
        float(p["DeEsser strength"]),
        float(p["DeEsser quality"]),
    )
    n_frames = len(samples) // 2
    buf_in = array.array("f", samples)
    buf_out = array.array("f", [0.0] * len(samples))
    in_ptr = (ctypes.c_float * len(buf_in)).from_buffer(buf_in)
    out_ptr = (ctypes.c_float * len(buf_out)).from_buffer(buf_out)
    lib.cfrk_process_interleaved(st, in_ptr, out_ptr, n_frames, block_size)
    lib.cfrk_destroy(st)
    return buf_out

lib_nat = load_lib(NATIVE_SO)
lib_z   = load_lib(ZERO_SO)

tracks = [
    "system_sounds_v100_Poff",
    "speech_v100_Poff",
    "music_synth_v100_Poff",
    "step_transients_v100_Poff",
    "stepped_pink_v100_Pdef",
]

tot_lf_diffs = 0
tot_hf_diffs = 0
tot_samples = 0

print("=== Zero-Accelerate vs Native Accelerate Bit-Exact Parity (bs=512) ===")
for name in tracks:
    cap_dir = oracle.CAPTURES_DIR / name
    t3 = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
    lf_in = oracle.interleave([t3[0], t3[1]])
    hf_in = oracle.interleave([t3[2], t3[3]])
    n_smp = len(lf_in)
    tot_samples += n_smp

    lf_nat = run_box_lib(lib_nat, "ControlFreakLF", lf_in, 512)
    lf_z   = run_box_lib(lib_z,   "ControlFreakLF", lf_in, 512)
    hf_nat = run_box_lib(lib_nat, "ControlFreakHF", hf_in, 512)
    hf_z   = run_box_lib(lib_z,   "ControlFreakHF", hf_in, 512)

    lf_memcmp = (lf_nat.tobytes() == lf_z.tobytes())
    hf_memcmp = (hf_nat.tobytes() == hf_z.tobytes())
    c_lf = oracle.compare_f32(lf_nat, lf_z)
    c_hf = oracle.compare_f32(hf_nat, hf_z)
    tot_lf_diffs += c_lf["diffs"]
    tot_hf_diffs += c_hf["diffs"]
    print(f"  [{name}] ({n_smp:,} samples):")
    print(f"    LF: {oracle.fmt_cmp('zero_accel vs native', c_lf)} | memcmp==0: {lf_memcmp}")
    print(f"    HF: {oracle.fmt_cmp('zero_accel vs native', c_hf)} | memcmp==0: {hf_memcmp}")

print(f"\nTOTAL ACROSS ALL 5 REAL TRACKS:")
print(f"  ControlFreakLF: {tot_lf_diffs} / {tot_samples:,} diffs (0 ULP, memcmp == 0: {tot_lf_diffs == 0})")
print(f"  ControlFreakHF: {tot_hf_diffs} / {tot_samples:,} diffs (0 ULP, memcmp == 0: {tot_hf_diffs == 0})")
