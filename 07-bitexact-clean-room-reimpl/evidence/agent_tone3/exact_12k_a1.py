import sys, os, json, array, ctypes, math, struct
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

lib = ctypes.CDLL(f'{sc}/libtbq4.dylib')
lib.test_bq4.argtypes = [ctypes.c_float]*5 + [ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
lib.test_bq4.restype = ctypes.c_int

N = 4096 + 512
imp = array.array('f', [0.0]) * (N * 4)
for c in range(4): imp[4096 * 4 + c] = 1.0

for tp, nm in [(3, "LP2"), (4, "HP2")]:
    out = oracle.run_box('Tone3', imp, in_ch=4, block_size=512, overrides=all_off_but_2 + [('Tone3', base2+1, float(tp)), ('Tone3', base2+3, 12000.0), ('Tone3', base2+5, 2.0)])
    h = [out[(4096+i)*4] for i in range(512)]
    hc = (ctypes.c_float * 512)(*h)
    b0 = h[0]; b1 = -2*b0 if tp==4 else 2*b0
    # Find ALL a1 in [4e-8 .. 6.5e-8] and a2 in [0.17157285..0.17157292] that give 0/512 diffs!
    a2_base = (2.0 - math.sqrt(2.0)) / (2.0 + math.sqrt(2.0))
    hits = []
    for da2 in range(-3, 4):
        a2 = math.nextafter(struct.unpack('>f', struct.pack('>f', a2_base))[0], 1.0 if da2>0 else 0.0) if da2!=0 else struct.unpack('>f', struct.pack('>f', a2_base))[0]
        # step da2 times
        a2 = struct.unpack('>f', struct.pack('>f', a2_base))[0]
        for _ in range(abs(da2)): a2 = math.nextafter(a2, 1.0 if da2>0 else 0.0)
        for k in range(0, 2000):
            a1 = 4.0e-8 + k * 1.0e-11
            if lib.test_bq4(b0, b1, b0, a1, a2, hc, 512) == 0:
                hits.append((a1, a2, da2))
    if hits:
        print(f"{nm}@12k: {len(hits)} hits, a1 in [{hits[0][0]:.9e} .. {hits[-1][0]:.9e}], da2={set(x[2] for x in hits)}")
    else:
        print(f"{nm}@12k: NO hits in [4e-8..6e-8]")

# Check exact candidate values for a1 at 12000 Hz!
PIf = struct.unpack('>f', struct.pack('>f', math.pi))[0]
print("\nCandidate a1 values at 12000 Hz:")
print(f"  1) -2*cos(PIf/2)/(1+1/sqrt(2))  = {-2*math.cos(PIf/2)/(1+1/math.sqrt(2)):.10e}")
print(f"  2) 2*(tan(PIf/4)^2-1)/(2+sqrt2) = {2*(math.tan(PIf/4)**2-1)/(1+math.sqrt(2)*math.tan(PIf/4)+math.tan(PIf/4)**2):.10e}")
print(f"  3) -2*cos(PIf/2)/sqrt(2)        = {-2*math.cos(PIf/2)/math.sqrt(2):.10e}")
# What about bilinear of analog pole with PIf?
# What about pi = 3.14159265f?
p8 = struct.unpack('>f', struct.pack('>f', 3.14159265))[0]
print(f"  4) pi=3.14159265f -> same PIf?  {p8 == PIf}")
# What about 12000 Hz with Q = 0.70710678f (1/sqrt(2)) vs 0.7071f?
print(f"  5) 2*cos(PIf/2)/(1+1/0.7071)    = {-2*math.cos(PIf/2)/(1+1/(2*0.7071)):.10e}")
# Wait: WHAT ABOUT A *NON-ZERO* a1 AT 12000 Hz FROM `atan` / `2*fs*tan` / `exp`?!
# Check: what is 2*(K^2-1)/(1+sqrt(2)*K+K^2) if K = tanf(PIf/4)? tanf(PIf/4) == 1.0f!
# What if K = sinf(PIf/4) / cosf(PIf/4)??
s4 = struct.unpack('>f', struct.pack('>f', math.sin(PIf/4)))[0]
c4 = struct.unpack('>f', struct.pack('>f', math.cos(PIf/4)))[0]
Ksc = s4 / c4
print(f"  6) K = sinf(PIf/4)/cosf(PIf/4) = {Ksc:.10f} -> a1 = {2*(Ksc*Ksc-1)/(1+math.sqrt(2)*Ksc+Ksc*Ksc):.10e}")
