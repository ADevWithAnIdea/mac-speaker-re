import sys, os, json, array, ctypes, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle
from stages.stage08_tone3 import _LIB, _Tone3SlotC

sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'

# Fix run_dyn17 in test_tone2_proto.c: below T, boost = clamp(slope * (T - lvl_db), 0, max_boost)!
# Also test BOTH sc_ord = 1, 2, 4 AND static_shelf_mode (0: K=2*tan(pi*f0/fs), 1: parallel LP1)!
c_src = open(f'{sc}/test_tone2_proto.c').read()
old_blk = '''        double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
        double clamped = max_boost - soft_knee(max_boost - cut, kw_hi);
        double g_db = (max_boost - clamped) + g_off;'''
new_blk = '''        // Upward bass boost BELOW thresh_db: g = clamp(slope * (thresh_db - lvl_db), 0, max_boost)
        double boost = slope * soft_knee(thresh_db - lvl_db, kw_lo);
        double clamped = max_boost - soft_knee(max_boost - boost, kw_hi);
        double g_db = clamped + g_off;'''
assert old_blk in c_src
open(f'{sc}/test_tone2_proto2.c', 'w').write(c_src.replace(old_blk, new_blk))
os.system(f'clang -O2 -shared -fPIC -framework Accelerate -o {sc}/libtest_tone2_proto2.dylib {sc}/test_tone2_proto2.c -lm')

lib_d = ctypes.CDLL(f'{sc}/libtest_tone2_proto2.dylib')
lib_d.run_dyn15.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double
]
lib_d.run_dyn17.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_int,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]
lib2 = ctypes.CDLL(f'{sc}/libbqm2_wrap.dylib')
lib2.run_bqm2_from_4ch.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
                                   ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                                   ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone2')
params = {int(p['id']): float(p['val']) for p in box['params']}
aux_recs = []
for i in range(10):
    b = 516 + i * 10
    if int(round(params[b+1])) & 2:
        aux_recs.append({
            'target': int(round(params[b+0])), 'A': params[b+2], 'B': params[b+3],
            'B_gain': params[b+4], 'B_freq': params[b+5],
            'M_en': int(round(params[b+6])), 'M': params[b+7], 'M_gain': params[b+8], 'M_freq': params[b+9],
        })

def morph(s, g_A, f_A, v):
    rec = next((r for r in aux_recs if r['target'] == s), None)
    if rec is None: return g_A, f_A
    A, B, g_B, f_B = rec['A'], rec['B'], rec['B_gain'], rec['B_freq']
    if v <= A: return g_A, f_A
    if v >= B: return g_B, f_B
    if rec['M_en']:
        M, g_M, f_M = rec['M'], rec['M_gain'], rec['M_freq']
        if v <= M:
            t = (v - A)/(M - A)
            return g_A + t*(g_M - g_A), f_A * ((f_M / f_A) ** t)
        t = (v - M)/(B - M)
        return g_M + t*(g_B - g_M), f_M * ((f_B / f_M) ** t)
    t = (v - A)/(B - A)
    return g_A + t*(g_B - g_A), f_A * ((f_B / f_A) ** t)

def run_tone2(x2, mvsc, sc_ord=2, order_mode=0, disable_slots=()):
    n_frames = len(x2) // 2
    L = array.array('f', x2[0::2])
    R = array.array('f', x2[1::2])
    pL = (ctypes.c_float * n_frames).from_buffer(L)
    pR = (ctypes.c_float * n_frames).from_buffer(R)
    tmpL = array.array('f', [0.0]*n_frames)
    tmpR = array.array('f', [0.0]*n_frames)
    ptL = (ctypes.c_float * n_frames).from_buffer(tmpL)
    ptR = (ctypes.c_float * n_frames).from_buffer(tmpR)

    def run_static_group(slot_list):
        if not slot_list: return
        c_slots = (_Tone3SlotC * len(slot_list))()
        for idx, s in enumerate(slot_list):
            base = 14 + s*10
            g, f0 = morph(s, params[base+2], params[base+3], mvsc)
            c_slots[idx].state = 3
            c_slots[idx].type = int(round(params[base+1]))
            c_slots[idx].gain_db = g
            c_slots[idx].f0 = f0
            c_slots[idx].f1_q = params[base+4]
            c_slots[idx].f2_order = params[base+5]
            c_slots[idx].f3 = params[base+6]
            c_slots[idx].ch_mask = int(round(params[base+7]))
        coeffs = (ctypes.c_double * (128*20))()
        nsec = _LIB.tone3_build_coeffs(c_slots, len(slot_list), 10, 1, 48000.0, coeffs, 128)
        lib2.run_bqm2_from_4ch(coeffs, nsec, pL, pR, ptL, ptR, n_frames)
        L[:] = tmpL; R[:] = tmpR

    att = params[622]; rel = params[623]; ar_en = int(round(params[624]))
    active = [s for s in range(50) if (int(round(params[14+s*10])) & 2) and (s not in disable_slots)]
    if order_mode == 1:
        stat = [s for s in active if int(round(params[14+s*10+1])) not in (15, 17)]
        dyns = [s for s in active if int(round(params[14+s*10+1])) in (15, 17)]
        run_static_group(stat)
        for s in dyns:
            base = 14 + s*10; tp = int(round(params[base+1]))
            g, f0 = morph(s, params[base+2], params[base+3], mvsc)
            if tp == 15: lib_d.run_dyn15(pL, pR, n_frames, 512, 48000.0, f0, params[base+4], g, params[base+5], params[base+6], att, rel, ar_en, 18.5, 4.0, 2.0, 0.1178)
            else:        lib_d.run_dyn17(pL, pR, n_frames, 512, 48000.0, f0, g, params[base+5], params[base+6], att, rel, ar_en, 18.5, 4.0, 2.0, 0.1178, sc_ord)
    else:
        batch = []
        for s in active:
            base = 14 + s*10; tp = int(round(params[base+1]))
            if tp in (15, 17):
                run_static_group(batch); batch = []
                g, f0 = morph(s, params[base+2], params[base+3], mvsc)
                if tp == 15: lib_d.run_dyn15(pL, pR, n_frames, 512, 48000.0, f0, params[base+4], g, params[base+5], params[base+6], att, rel, ar_en, 18.5, 4.0, 2.0, 0.1178)
                else:        lib_d.run_dyn17(pL, pR, n_frames, 512, 48000.0, f0, g, params[base+5], params[base+6], att, rel, ar_en, 18.5, 4.0, 2.0, 0.1178, sc_ord)
            else:
                batch.append(s)
        run_static_group(batch)

    out = array.array('f', [0.0]*(2*n_frames))
    out[0::2] = L; out[1::2] = R
    return out

for om, olabel in [(0, "strict slot order"), (1, "all static then dyn")]:
    for sco in [1, 2, 4]:
        if om == 1 and sco != 2: continue
        res = []
        for vtag, v in [("v025", 0.25), ("v050", 0.50), ("v075", 0.75), ("v100", 1.00)]:
            cap = f'/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_{vtag}_Poff'
            x2 = oracle.read_f32(f'{cap}/04_XTC.f32')
            y_ref = oracle.read_f32(f'{cap}/05_Tone2.f32')
            pred = run_tone2(x2, v, sc_ord=sco, order_mode=om)
            cmp = oracle.compare_f32(y_ref, pred)
            res.append(f"{vtag}:{cmp['snr_db']:5.2f}dB({cmp['max_abs']:.3f})")
        print(f"Tone2 ({olabel:19s}, sc_ord={sco}): " + " | ".join(res))

# Also test Tone2 with Slot 8 disabled vs oracle with Slot 8 disabled (at v075) AND Slot 8 soloed!
cap = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff'
x2 = oracle.read_f32(f'{cap}/04_XTC.f32')
y_no8 = oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.75, overrides=[('Tone2', 94, 1.0)])
p_no8_strict = run_tone2(x2, 0.75, sc_ord=2, order_mode=0, disable_slots=(8,))
p_no8_stat1  = run_tone2(x2, 0.75, sc_ord=2, order_mode=1, disable_slots=(8,))
print("\n=== Ablation at v075 (steady [2048:]) ===")
print("  Without Slot 8 (strict slot order):  ", oracle.compare_f32(y_no8[2048*2:], p_no8_strict[2048*2:])['snr_db'], "dB")
print("  Without Slot 8 (all static then dyn):", oracle.compare_f32(y_no8[2048*2:], p_no8_stat1[2048*2:])['snr_db'], "dB")
# Solo Slot 8 on x2 at v050 and v075!
other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]
for v in [0.50, 0.75]:
    y_s8 = oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=v, overrides=other_off)
    for sco in [1, 2, 4]:
        p_s8 = run_tone2(x2, v, sc_ord=sco, order_mode=0, disable_slots=[s for s in range(25) if s != 8])
        cmp = oracle.compare_f32(y_s8[2048*2:], p_s8[2048*2:])
        print(f"  Solo Slot 8 (v={v:.2f}, sc_ord={sco}): SNR={cmp['snr_db']:6.2f} dB max_abs={cmp['max_abs']:.4f}")
