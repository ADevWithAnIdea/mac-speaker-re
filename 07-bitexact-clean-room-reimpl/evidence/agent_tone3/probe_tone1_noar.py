import sys, array, ctypes, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

cap = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff'
x2 = oracle.read_f32(f'{cap}/02_VirtBass.f32')
y_ref_ar   = oracle.read_f32(f'{cap}/03_Tone1.f32')
y_ref_noar = oracle.run_box('Tone1', x2, in_ch=2, block_size=512, overrides=[('Tone1', 618, 0.0)])

# Also check how close y_ref_noar and y_ref_ar are!
print("Oracle AR vs noAR on system_sounds:", oracle.compare_f32(y_ref_ar, y_ref_noar)['snr_db'], "dB")

sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
lib = ctypes.CDLL(f'{sc}/libtest_tone1_proto.dylib')
lib.run_tone1_proto.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int
]
n_frames = len(x2) // 2
out = array.array('f', [0.0] * len(x2))
in_ptr = (ctypes.c_float * len(x2)).from_buffer(x2)
out_ptr = (ctypes.c_float * len(x2)).from_buffer(out)

print("\n=== Sweep fc_lpf on noAR (att=0, rel=0) vs Oracle noAR (steady [1921:]) ===")
for fc in [15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0]:
    lib.run_tone1_proto(in_ptr, out_ptr, n_frames, fc, 0.0, 0.0, -2.098, 4.0, 0.1178, 0, 1)
    cmp = oracle.compare_f32(y_ref_noar[1921*2:], out[1921*2:])
    print(f"  noAR fc={fc:5.1f} Hz: SNR={cmp['snr_db']:6.2f} dB  max_abs={cmp['max_abs']:.4f}")

print("\n=== Sweep fc_lpf on AR (att=100, rel=200) vs Oracle AR ===")
for fc in [20.0, 30.0, 40.0, 60.0, 100.0, 200.0, 1000.0]:
    lib.run_tone1_proto(in_ptr, out_ptr, n_frames, fc, 100.0, 200.0, -2.098, 4.0, 0.1178, 0, 1)
    cmp = oracle.compare_f32(y_ref_ar, out)
    print(f"  AR   fc={fc:6.1f} Hz: SNR={cmp['snr_db']:6.2f} dB  max_abs={cmp['max_abs']:.4f}")

# Check AR with different tau scalings (e.g. tau = ms / 2.2 or ms / 3 or ms / ln(9) = 2.197!)
print("\n=== Sweep tau_scale (att=100*k, rel=200*k) with fc=35 Hz and fc=1000 Hz ===")
for fc in [35.0, 1000.0]:
    for k in [0.2, 0.3, 0.4, 0.455, 0.5, 0.6, 0.8, 1.0]:
        lib.run_tone1_proto(in_ptr, out_ptr, n_frames, fc, 100.0*k, 200.0*k, -2.098, 4.0, 0.1178, 0, 1)
        cmp = oracle.compare_f32(y_ref_ar, out)
        print(f"  fc={fc:6.1f} k={k:.3f}: SNR={cmp['snr_db']:6.2f} dB  max_abs={cmp['max_abs']:.4f}")
