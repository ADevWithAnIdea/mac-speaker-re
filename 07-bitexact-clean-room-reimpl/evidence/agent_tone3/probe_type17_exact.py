import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

# Crack exact static filter formula of type=17 (Tone2 Slot 8)!
# Disable all other slots AND disable Aux record 0 (p517=0) so Slot 8 uses raw params p96(g), p97(f0), p98(f1)!
other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8] + [('Tone2', 517, 0.0)]
fs = 48000.0
amp = 1e-5
N = 4096
imp = array.array('f', [0.0]*(N*2))
imp[2048*2] = amp; imp[2048*2+1] = amp

print("=== Tone2 Slot 8 (type=17) with Aux OFF, varying g, f0, f1 (bs=1 and bs=512) ===")
for g, f0, f1 in [
    (6.0, 400.0, 4.20902),
    (6.0, 400.0, 2.0),
    (6.0, 400.0, 1.0),
    (6.0, 400.0, 0.70710678),
    (12.0, 400.0, 4.20902),
    (3.5, 360.0, 4.20902),
    (18.0, 400.0, 4.20902),
]:
    ovs = other_off + [('Tone2', 96, g), ('Tone2', 97, f0), ('Tone2', 98, f1)]
    o1   = oracle.run_box('Tone2', imp, in_ch=2, block_size=1,   mvsc=1.0, overrides=ovs)
    o512 = oracle.run_box('Tone2', imp, in_ch=2, block_size=512, mvsc=1.0, overrides=ovs)
    h1   = [o1[(2048+i)*2]/amp   for i in range(64)]
    h512 = [o512[(2048+i)*2]/amp for i in range(64)]
    p1   = h1[2] / h1[1] if abs(h1[1]) > 1e-12 else 0.0
    p1_2 = h1[3] / h1[2] if abs(h1[2]) > 1e-12 else 0.0
    p5   = h512[2] / h512[1] if abs(h512[1]) > 1e-12 else 0.0
    # Effective 1st-order pole frequency:
    fp1 = math.atan((1-p1)/(1+p1))*fs/math.pi if 0 < p1 < 1 else 0
    fp5 = math.atan((1-p5)/(1+p5))*fs/math.pi if 0 < p5 < 1 else 0
    print(f"  g={g:4.1f} f0={f0:5.1f} f1={f1:6.3f} | bs1: h0={h1[0]:.6f} p={p1:.6f}/{p1_2:.6f} (fp={fp1:6.1f}Hz) | bs512: h0={h512[0]:.6f} p={p5:.6f} (fp={fp5:6.1f}Hz)")
