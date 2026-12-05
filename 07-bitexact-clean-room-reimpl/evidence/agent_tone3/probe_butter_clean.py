import sys, os, array, math, ctypes
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'

# Probe Tone3 Slot 2 (type=3 LPF) and Slot 5 (type=4 HPF) at clean exact frequencies:
# 12000 Hz (K = tan(pi/4) = 1.0 EXACT!), 8000 Hz (K = 1/sqrt(3)), 6000 Hz, 4000 Hz, 1000 Hz, 2495.0686 Hz!
# Use order = 2 first (single biquad, trivial 0-ULP extraction via libfind_bq.dylib!) AND order = 4 at 12000 Hz!
# First disable all Tone3 slots except Slot 2 (base = 14 + 2*10 = 34? Wait: check Tone3 slot bases!)
import json
intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone3')
slot_bases = [int(p['id']) for p in box['params'] if p['name'] == 'state']
params = {int(p['id']): float(p['val']) for p in box['params']}
print("Tone3 Slot 2 base:", slot_bases[2], "type:", params[slot_bases[2]+1], "f0:", params[slot_bases[2]+3], "ord:", params[slot_bases[2]+5], "ch:", params[slot_bases[2]+7])

# Disable all slots except Slot 2, set PhaseFlip=0 (p9=0), Slot 2 ch_mask=15 (all 4 ch), order=2!
base2 = slot_bases[2]
all_off_but_2 = [('Tone3', 9, 0.0)] + [('Tone3', b, 1.0) for i, b in enumerate(slot_bases) if i != 2 and (int(round(params[b])) & 2)]
all_off_but_2 += [('Tone3', base2 + 7, 15.0)]

# Load libfind_bq.dylib (exact 0-ULP biquad extractor!)
# Wait: check find_bq.c signature first!
print(open(f'{sc}/find_bq.c').read()[:400])
