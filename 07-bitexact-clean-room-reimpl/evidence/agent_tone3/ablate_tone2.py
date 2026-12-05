import sys, json, array, ctypes, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
lib_d = ctypes.CDLL(f'{sc}/libtest_tone2_proto2.dylib')
lib_d.run_dyn15.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double
]

intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone2')
params = {int(p['id']): float(p['val']) for p in box['params']}
att = params[622]; rel = params[623]; ar_en = int(round(params[624]))

cap = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff'
x2 = oracle.read_f32(f'{cap}/04_XTC.f32')
n_frames = len(x2) // 2

print("=== 1. Solo EACH of Tone2's 5 type=15 slots on system_sounds (04_XTC.f32) ===")
for slot in [0, 2, 3, 10, 13]:
    other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != slot]
    y_ora = oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.75, overrides=other_off)
    base = 14 + slot*10
    L = array.array('f', x2[0::2]); R = array.array('f', x2[1::2])
    pL = (ctypes.c_float * n_frames).from_buffer(L)
    pR = (ctypes.c_float * n_frames).from_buffer(R)
    lib_d.run_dyn15(pL, pR, n_frames, 512, 48000.0,
                    params[base+3], params[base+4], params[base+2], params[base+5], params[base+6],
                    att, rel, ar_en, 18.5, 4.0, 2.0, 0.1178)
    pred = array.array('f', [0.0]*len(x2)); pred[0::2] = L; pred[1::2] = R
    cmp = oracle.compare_f32(y_ora[2048*2:], pred[2048*2:])
    cmp_bypass = oracle.compare_f32(y_ora[2048*2:], x2[2048*2:])
    print(f"  Slot {slot:2d} (f0={params[base+3]:7.2f}, Q={params[base+4]:.1f}, g={params[base+2]:+.2f}, R={params[base+5]:.1f}, T={params[base+6]:.2f}): "
          f"SNR={cmp['snr_db']:6.2f} dB (max={cmp['max_abs']:.4f}) | bypass_SNR={cmp_bypass['snr_db']:5.2f} dB")

# 2. Check cascade order between Slot 5 (static HP4 @ 80Hz) and Slot 3 (dyn15 @ 120Hz) — AND Slot 1 (static pk @ 640Hz) and Slot 0 (dyn15 @ 1910Hz)
# Specifically: test Slot 3 (dyn15 @ 120Hz) + Slot 5 (HP4 @ 80Hz) together vs Slot 3->5 vs Slot 5->3!
print("\n=== 2. Order test: Slot 3 (dyn15 @ 120Hz) + Slot 5 (static HP4 @ 80Hz) ===")
only_35 = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s not in (3, 5)]
y_35 = oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_35)
# Run Slot 3 alone then Slot 5 alone (via oracle!), vs Slot 5 alone then Slot 3 alone (via oracle!)
only_3 = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 3]
only_5 = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 5]
y_3_then_5 = oracle.run_box('Tone2', oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_3),
                            in_ch=2, block_size=512, mvsc=0.75, overrides=only_5)
y_5_then_3 = oracle.run_box('Tone2', oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_5),
                            in_ch=2, block_size=512, mvsc=0.75, overrides=only_3)
print("  Oracle(3+5) vs Oracle(3)->Oracle(5):", oracle.compare_f32(y_35[4096*2:], y_3_then_5[4096*2:])['snr_db'], "dB")
print("  Oracle(3+5) vs Oracle(5)->Oracle(3):", oracle.compare_f32(y_35[4096*2:], y_5_then_3[4096*2:])['snr_db'], "dB")

# Also test Slot 3 (dyn15 @ 120Hz) + Slot 8 (dyn17 @ 366Hz): 3->8 vs 8->3!
print("\n=== 3. Order test: Slot 3 (dyn15 @ 120Hz) + Slot 8 (dyn17 @ 366Hz) ===")
only_38 = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s not in (3, 8)]
only_8  = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]
y_38 = oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_38)
y_3_then_8 = oracle.run_box('Tone2', oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_3),
                            in_ch=2, block_size=512, mvsc=0.75, overrides=only_8)
y_8_then_3 = oracle.run_box('Tone2', oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.75, overrides=only_8),
                            in_ch=2, block_size=512, mvsc=0.75, overrides=only_3)
print("  Oracle(3+8) vs Oracle(3)->Oracle(8):", oracle.compare_f32(y_38[4096*2:], y_3_then_8[4096*2:])['snr_db'], "dB")
print("  Oracle(3+8) vs Oracle(8)->Oracle(3):", oracle.compare_f32(y_38[4096*2:], y_8_then_3[4096*2:])['snr_db'], "dB")
