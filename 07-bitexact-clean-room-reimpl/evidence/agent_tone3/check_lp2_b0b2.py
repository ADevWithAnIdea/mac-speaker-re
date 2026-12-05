import sys, os, json, array, ctypes, struct, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone3')
slot_bases = [int(p['id']) for p in box['params'] if p['name'] == 'state']
params = {int(p['id']): float(p['val']) for p in box['params']}
base2 = slot_bases[2]
all_off_but_2 = [('Tone3', 9, 0.0)] + [('Tone3', b, 1.0) for i, b in enumerate(slot_bases) if i != 2 and (int(round(params[b])) & 2)]
all_off_but_2 += [('Tone3', base2 + 7, 15.0)]

# Compile tiny exact biquad tester!
c_code = r'''
#include <Accelerate/Accelerate.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
int test_bq4(float b0, float b1, float b2, float a1, float a2, const float *ref, size_t n) {
    double c[20];
    for (int ch=0; ch<4; ch++) { c[ch*5+0]=b0; c[ch*5+1]=b1; c[ch*5+2]=b2; c[ch*5+3]=a1; c[ch*5+4]=a2; }
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(c, 1, 4);
    float in[4][512]={0}, out[4][512]={0};
    for (int ch=0; ch<4; ch++) in[ch][0] = 1.0f;
    const float *ins[4]={in[0],in[1],in[2],in[3]};
    float *outs[4]={out[0],out[1],out[2],out[3]};
    vDSP_biquadm(s, ins, 1, outs, 1, n);
    vDSP_biquadm_DestroySetup(s);
    int d=0; for (size_t i=0; i<n; i++) if (memcmp(&out[0][i], &ref[i], 4) != 0) d++;
    return d;
}
'''
open(f'{sc}/tbq4.c', 'w').write(c_code)
os.system(f'clang -O2 -shared -fPIC -framework Accelerate -o {sc}/libtbq4.dylib {sc}/tbq4.c')
lib = ctypes.CDLL(f'{sc}/libtbq4.dylib')
lib.test_bq4.argtypes = [ctypes.c_float]*5 + [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
lib.test_bq4.restype = ctypes.c_int

N = 4096 + 512
imp = array.array('f', [0.0]) * (N * 4)
for c in range(4): imp[4096 * 4 + c] = 1.0

# 1. Check LP2 @ 2495.0686 Hz: is b0 == b2 possible with 0/512 diffs?!
out = oracle.run_box('Tone3', imp, in_ch=4, block_size=512, overrides=all_off_but_2 + [('Tone3', base2+1, 3.0), ('Tone3', base2+3, 2495.068603515625), ('Tone3', base2+5, 2.0)])
h = [out[(4096+i)*4] for i in range(512)]
hc = (ctypes.c_float * 512)(*h)
b0_o = h[0]
a1_o = -1.5440027713775635; a2_o = 0.6301781535148621
print("LP2 @ 2495.0686 Hz:")
print("  h[0..3]:", [f"{x:.10f}" for x in h[:4]])
print("  symmetric (b0, 2*b0, b0) diffs:", lib.test_bq4(b0_o, 2*b0_o, b0_o, a1_o, a2_o, hc, 512))
print("  found    (b0, b1, b2)    diffs:", lib.test_bq4(0.02154386043548584, 0.04308771714568138, 0.021543851122260094, a1_o, a2_o, hc, 512))
# Check exact b1 = h[1] + a1*h[0] and b2 = h[2] + a1*h[1] + a2*h[0]!
print("  exact b1 = h[1]+a1*h[0] =", f"{h[1]+a1_o*h[0]:.10f}", "vs 2*h[0] =", f"{2*h[0]:.10f}")
print("  exact b2 = h[2]+a1*h[1]+a2*h[0] =", f"{h[2]+a1_o*h[1]+a2_o*h[0]:.10f}", "vs h[0] =", f"{h[0]:.10f}")

# 2. Check LP2 @ 12000 Hz! Read exact a1 directly from h[3] / h[2]!!
# At 12000 Hz, h[0]=b0, h[1]=b1-a1*b0, h[2]=b2-a1*h[1]-a2*h[0], h[3]=-a1*h[2]-a2*h[1]!
out12 = oracle.run_box('Tone3', imp, in_ch=4, block_size=512, overrides=all_off_but_2 + [('Tone3', base2+1, 3.0), ('Tone3', base2+3, 12000.0), ('Tone3', base2+5, 2.0)])
h12 = [out12[(4096+i)*4] for i in range(64)]
hc12 = (ctypes.c_float * 512)(*[out12[(4096+i)*4] for i in range(512)])
print("\nLP2 @ 12000 Hz:")
print("  h[0..6]:", [f"{x:.10f}" for x in h12[:7]])
# Solve a1, a2 from h12[3], h12[4] (exact!)
# h[3] = -a1*h[2] - a2*h[1]; h[4] = -a1*h[3] - a2*h[2]
det = h12[2]*h12[2] - h12[1]*h12[3]
a1_12 = -(h12[3]*h12[2] - h12[1]*h12[4]) / det
a2_12 = -(h12[2]*h12[4] - h12[3]*h12[3]) / det
print(f"  Exact a1 = {a1_12:+.12e}, a2 = {a2_12:.10f} (f64 = {(2-math.sqrt(2))/(2+math.sqrt(2)):.10f})")
print(f"  Compare -2*cosf(PIf/2)/(1+1/sqrt(2)) = {(-2.0*math.cos(struct.unpack('>f', struct.pack('>f', math.pi/2))[0]))/(1+1/math.sqrt(2)):+.12e}")
print("  test_bq4(b0, 2*b0, b0, 0.0, a2_f64) diffs:", lib.test_bq4(h12[0], 2*h12[0], h12[0], 0.0, (2-math.sqrt(2))/(2+math.sqrt(2)), hc12, 512))
print("  test_bq4(b0, 2*b0, b0, a1_12, a2_12) diffs:", lib.test_bq4(h12[0], 2*h12[0], h12[0], a1_12, a2_12, hc12, 512))
# Sweep a1 around a1_12 in steps of 1e-9!
for k in range(-20, 21):
    a1_t = a1_12 + k * 2e-9
    d = lib.test_bq4(h12[0], 2*h12[0], h12[0], a1_t, a2_12, hc12, 512)
    if d <= 2:
        print(f"  HIT LP2@12k: a1={a1_t:+.12e} a2={a2_12:.10f} diffs={d}/512")
