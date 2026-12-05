import sys, os, json, array, math, ctypes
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

# Check LP2 @ 2495.0686 Hz and LP2 @ 12000 Hz DIRECTLY: h[0] IS EXACTLY b0! h[1] = b1 - a1*b0! h[2] = b2 - a1*h[1] - a2*h[0]!
N = 4096 + 512
imp = array.array('f', [0.0]) * (N * 4)
for c in range(4): imp[4096 * 4 + c] = 1.0

for tp, tname in [(3, "LP2"), (4, "HP2")]:
    for f0 in [100.0, 1000.0, 2495.068603515625, 4000.0, 6000.0, 8000.0, 12000.0, 16000.0]:
        ovs = all_off_but_2 + [('Tone3', base2+1, float(tp)), ('Tone3', base2+3, f0), ('Tone3', base2+5, 2.0)]
        out = oracle.run_box('Tone3', imp, in_ch=4, block_size=512, overrides=ovs)
        h = [out[(4096+i)*4] for i in range(64)]
        # Exact double bilinear prediction:
        K = math.tan(math.pi * f0 / 48000.0); c = math.sqrt(2.0); d = 1 + c*K + K*K
        a1_d = 2*(K*K - 1)/d; a2_d = (1 - c*K + K*K)/d
        b0_d = (1.0/d) if tp==4 else (K*K/d)
        # Check h[0] (EXACT b0!) vs b0_d and vs ((1+a2) +- a1)/4!
        # Also solve a1, a2 from h[3..30] in double:
        s11=s12=s22=r1=r2=0.0
        for n in range(3, 30):
            x1, x2, y = -h[n-1], -h[n-2], h[n]
            s11+=x1*x1; s12+=x1*x2; s22+=x2*x2; r1+=x1*y; r2+=x2*y
        det = s11*s22 - s12*s12
        a1_f = (s22*r1 - s12*r2)/det; a2_f = (s11*r2 - s12*r1)/det
        b0_f = h[0]; b1_f = h[1] + a1_f*h[0]; b2_f = h[2] + a1_f*h[1] + a2_f*h[0]
        print(f"  {tname} f0={f0:10.4f}: h0={b0_f:.10f} (b0_d={b0_d:.10f}, diff={b0_f-b0_d:+.2e}) | b2-b0={b2_f-b0_f:+.2e} | a1={a1_f:+.10f} (diff={a1_f-a1_d:+.2e}) a2={a2_f:+.10f} (diff={a2_f-a2_d:+.2e})")
