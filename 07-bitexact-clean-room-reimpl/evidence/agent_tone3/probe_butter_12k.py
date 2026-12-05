import sys, os, json, array, math, ctypes
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone3')
slot_bases = [int(p['id']) for p in box['params'] if p['name'] == 'state']
params = {int(p['id']): float(p['val']) for p in box['params']}

base2 = slot_bases[2] # type=3 LPF
all_off_but_2 = [('Tone3', 9, 0.0)] + [('Tone3', b, 1.0) for i, b in enumerate(slot_bases) if i != 2 and (int(round(params[b])) & 2)]
all_off_but_2 += [('Tone3', base2 + 7, 15.0)]

# Compile clean 4ch biquad finder (with exact 0-ULP check!)
lib_fb = ctypes.CDLL(f'{sc}/libfind_bq.dylib')
lib_fb.find_exact_bq.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.POINTER(ctypes.c_float)]
lib_fb.find_exact_bq.restype = ctypes.c_int

N = 4096 + 512
imp = array.array('f', [0.0]) * (N * 4)
for c in range(4): imp[4096 * 4 + c] = 1.0

print("=== Exact 0-ULP Butterworth LP2 (type=3, ord=2) & HP2 (type=4, ord=2) at clean freqs ===")
for tp, tname in [(3, "LP2"), (4, "HP2")]:
    for f0 in [100.0, 1000.0, 2495.068603515625, 4000.0, 6000.0, 8000.0, 12000.0, 16000.0]:
        ovs = all_off_but_2 + [('Tone3', base2+1, float(tp)), ('Tone3', base2+3, f0), ('Tone3', base2+5, 2.0)]
        out = oracle.run_box('Tone3', imp, in_ch=4, block_size=512, overrides=ovs)
        h = (ctypes.c_float * 512)(*[out[(4096+i)*4] for i in range(512)])
        K = math.tan(math.pi * f0 / 48000.0)
        c = math.sqrt(2.0); d = 1.0 + c*K + K*K
        a1_th = 2.0*(K*K - 1.0)/d; a2_th = (1.0 - c*K + K*K)/d
        out5 = (ctypes.c_float * 5)()
        ok = lib_fb.find_exact_bq(a1_th, a2_th, h, 512, out5)
        import struct
        def ulpd(a, b):
            ua = struct.unpack('>i', struct.pack('>f', a))[0]
            ub = struct.unpack('>i', struct.pack('>f', b))[0]
            sa = -(ua & 0x7fffffff) if ua < 0 else ua
            sb = -(ub & 0x7fffffff) if ub < 0 else ub
            return sa - sb
        da1 = ulpd(out5[3], a1_th)
        da2 = ulpd(out5[4], a2_th)
        b0_norm = ((1.0 + out5[4]) - out5[3])*0.25 if tp==4 else ((1.0 + out5[4]) + out5[3])*0.25
        db0 = ulpd(out5[0], b0_norm)
        print(f"  {tname} f0={f0:10.4f}: exact={ok} dULP_vs_f64(a1={da1:+2d}, a2={da2:+2d}, b0_vs_norm={db0:+2d}) | a1={out5[3]:+.9f} a2={out5[4]:+.9f} b0={out5[0]:.9f}")
