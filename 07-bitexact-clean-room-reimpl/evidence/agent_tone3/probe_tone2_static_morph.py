import sys, os, json, array, math, ctypes
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

# Verify our Tone2 Aux morphing law on ALL 11 static slots of Tone2 (6 dynamic slots disabled!)
# across mvsc = 0.0, 0.25, 0.5, 0.75, 1.0!
intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone2')
params = {int(p['id']): float(p['val']) for p in box['params']}
pnames = {int(p['id']): p['name'] for p in box['params']}

# Print exact names of Aux block p516..p525!
print("Aux record 0 param names:")
for pid in range(516, 526):
    print(f"  p{pid}: {pnames[pid]} = {params[pid]}")

# Extract all 10 Aux records (p516..p615, stride 10)
aux_recs = []
for i in range(10):
    b = 516 + i * 10
    st = int(round(params[b + 1]))
    if st & 2:
        aux_recs.append({
            'target': int(round(params[b + 0])),
            'state': st,
            'A': params[b + 2],
            'B': params[b + 3],
            'B_gain': params[b + 4],
            'B_freq': params[b + 5],
            'M_en': int(round(params[b + 6])),
            'M': params[b + 7],
            'M_gain': params[b + 8],
            'M_freq': params[b + 9],
        })
print(f"\nActive Aux records ({len(aux_recs)}):")
for r in aux_recs:
    print(" ", r)

# Apply piecewise-linear (gain dB) / piecewise-log (freq Hz) morph and build static Tone2 coeffs via libstage08!
# Wait: libstage08 currently builds 4-ch coeffs; let's check our 2-ch vDSP_biquadm on Tone2 static slots!
dyn_slots = [0, 2, 3, 8, 10, 13]
dyn_off = [('Tone2', 14 + s*10, 1.0) for s in dyn_slots]

# Test Slot 1, Slot 5, Slot 11, Slot 14, Slot 15 INDIVIDUALLY at mvsc=0.25, 0.5, 0.75, 1.0 using oracle(..., mvsc=v)!
N = 4096
imp = array.array('f', [0.0] * (N * 2))
imp[2048 * 2] = 1.0; imp[2048 * 2 + 1] = 1.0

def morph_slot(slot_idx, g_A, f_A, v):
    rec = next((r for r in aux_recs if r['target'] == slot_idx), None)
    if rec is None:
        return g_A, f_A
    A, B = rec['A'], rec['B']
    g_B, f_B = rec['B_gain'], rec['B_freq']
    if rec['M_en']:
        M, g_M, f_M = rec['M'], rec['M_gain'], rec['M_freq']
        if v <= A: return g_A, f_A
        if v >= B: return g_B, f_B
        if v <= M:
            t = (v - A) / (M - A) if M > A else 0.0
            return g_A + t*(g_M - g_A), f_A * ((f_M / f_A) ** t)
        else:
            t = (v - M) / (B - M) if B > M else 0.0
            return g_M + t*(g_B - g_M), f_M * ((f_B / f_M) ** t)
    else:
        if v <= A: return g_A, f_A
        if v >= B: return g_B, f_B
        t = (v - A) / (B - A) if B > A else 0.0
        return g_A + t*(g_B - g_A), f_A * ((f_B / f_A) ** t)

# Verify against Tone2 with ONLY static slots enabled, via stage08_tone3's design formulas!
# Build a quick 2ch test using libstage08.dylib? Wait: libstage08 has tone3_build_coeffs (4ch),
# we can pass ch_mask=3 (ch0,ch1) and run 4ch with ch2=ch3=0 OR call vDSP_biquadm(2ch)!
# Wait: let's check if 2ch vDSP_biquadm vs Tone2 static cascade (all 11 static slots!) matches across mvsc!
sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
from stages.stage08_tone3 import _LIB, _Tone3SlotC

# Compile tiny 2-ch vDSP_biquadm wrapper taking 4ch coeff table (extracting ch0, ch1)
open(f'{sc}/bqm2_wrap.c', 'w').write(r'''
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
void run_bqm2_from_4ch(const double *c4, size_t n_sec, const float *inL, const float *inR, float *outL, float *outR, size_t n) {
    double *c2 = (double *)malloc(n_sec * 10 * sizeof(double));
    for (size_t s = 0; s < n_sec; s++) {
        for (int k = 0; k < 5; k++) {
            c2[s*10 + 0 + k] = c4[s*20 + 0 + k];
            c2[s*10 + 5 + k] = c4[s*20 + 5 + k];
        }
    }
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(c2, n_sec, 2);
    const float *ins[2] = {inL, inR};
    float *outs[2] = {outL, outR};
    vDSP_biquadm(setup, ins, 1, outs, 1, n);
    vDSP_biquadm_DestroySetup(setup);
    free(c2);
}
''')
os.system(f'clang -O2 -shared -fPIC -framework Accelerate -o {sc}/libbqm2_wrap.dylib {sc}/bqm2_wrap.c')
lib2 = ctypes.CDLL(f'{sc}/libbqm2_wrap.dylib')
lib2.run_bqm2_from_4ch.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
                                   ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                                   ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

print("\n=== Tone2 ALL 11 STATIC SLOTS (Aux morphed!) vs Oracle across mvsc ===")
for v in [0.0, 0.25, 0.5, 0.75, 1.0]:
    out = oracle.run_box('Tone2', imp, in_ch=2, block_size=512, mvsc=v, overrides=dyn_off)
    href = array.array('f', [out[(2048+i)*2] for i in range(512)])

    c_slots = (_Tone3SlotC * 50)()
    for s in range(50):
        base = 14 + s * 10
        st = int(round(params[base]))
        if s in dyn_slots: st = 1
        g = params[base + 2]; f0 = params[base + 3]
        if st & 2:
            g, f0 = morph_slot(s, g, f0, v)
        c_slots[s].state = 3 if (st & 2) else 1
        c_slots[s].type = int(round(params[base + 1]))
        c_slots[s].gain_db = g
        c_slots[s].f0 = f0
        c_slots[s].f1_q = params[base + 4]
        c_slots[s].f2_order = params[base + 5]
        c_slots[s].f3 = params[base + 6]
        c_slots[s].ch_mask = int(round(params[base + 7]))

    coeffs = (ctypes.c_double * (128 * 20))()
    nsec = _LIB.tone3_build_coeffs(c_slots, 50, 10, 1, 48000.0, coeffs, 128)
    inL = (ctypes.c_float * 512)(); inL[0] = 1.0
    inR = (ctypes.c_float * 512)(); inR[0] = 1.0
    oL = (ctypes.c_float * 512)(); oR = (ctypes.c_float * 512)()
    lib2.run_bqm2_from_4ch(coeffs, nsec, inL, inR, oL, oR, 512)
    pred = array.array('f', [oL[i] for i in range(512)])
    cmp = oracle.compare_f32(href, pred)
    print(f"  mvsc={v:.2f} (nsec={nsec}): SNR={cmp['snr_db']:7.2f} dB  max_abs={cmp['max_abs']:.3e}")
