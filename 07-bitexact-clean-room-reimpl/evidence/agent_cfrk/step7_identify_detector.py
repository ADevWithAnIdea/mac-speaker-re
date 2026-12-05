"""Step 7: Identify the EXACT quantity measured by the Saturator's adaptive detector."""
import array
import math
import random
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def run_sat(sig, bs=64, max_sat=20.0, flavor=1, box="ControlFreakLF"):
    ov = [
        (box, 14, 0),
        (box, 16, 1),
        (box, 1, 0),
        (box, 19, 0),
        (box, 10, flavor),
        (box, 17, max_sat),
    ]
    return oracle.run_box(box, sig, in_ch=2, block_size=bs, overrides=ov)

q = array.array("f", [2.0**-14, 0.0] + [0.0]*1022)
c1 = run_sat(q, bs=512)[0] / (2.0**-14)
c3_max = c1 - run_sat(array.array("f", [1.0, 1.0]*16), bs=16)[0]

def probe_wave(name, gen_fn, N=12000, bs=64):
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = gen_fn(i)
        s[i*2] = v; s[i*2+1] = v
    # Put a known probe 0.5 at the very end? No, use a signal that has |v| >= 0.5 near the end!
    o = run_sat(s, bs=bs)
    # Find sample in last block with max |x|
    best_i = max(range(N - bs, N), key=lambda i: abs(s[i*2]))
    x = s[best_i*2]
    y = o[best_i*2]
    c3 = (c1 * x - y) / (x**3)
    s_db = 10.0 * math.log10(max(c3 / c3_max, 1e-12))
    # Also find onset block where c3 drops below 0.999 * c3_max
    onset = None
    for blk in range(N // bs):
        bi = max(range(blk*bs, (blk+1)*bs), key=lambda i: abs(s[i*2]))
        bx = s[bi*2]
        if abs(bx) > 0.1:
            bc3 = (c1*bx - o[bi*2]) / (bx**3)
            if bc3 < 0.9999 * c3_max:
                onset = blk * bs
                break
    print(f"  {name:34s}: onset={str(onset):>6s}  end_S_dB={s_db:+8.4f}")

print("=== 1. WAVEFORM ZOO (bs=64, N=12000) ===")
probe_wave("DC 1.0", lambda i: 1.0)
probe_wave("DC 1e-4", lambda i: 1e-4 if i < 11900 else 1.0)
probe_wave("zeros then DC 1.0 at 2000", lambda i: 0.0 if i < 2000 else 1.0)
probe_wave("sine 50 Hz", lambda i: math.sin(2*math.pi*50*i/48000))
probe_wave("sine 200 Hz", lambda i: math.sin(2*math.pi*200*i/48000))
probe_wave("sine 1000 Hz", lambda i: math.sin(2*math.pi*1000*i/48000))
probe_wave("sine 4000 Hz", lambda i: math.sin(2*math.pi*4000*i/48000))
probe_wave("sine 12000 Hz", lambda i: math.sin(2*math.pi*12000*i/48000))
probe_wave("sine 20000 Hz", lambda i: math.sin(2*math.pi*20000*i/48000))
probe_wave("Nyquist (+1,-1)", lambda i: 1.0 if i%2==0 else -1.0)
probe_wave("square 1000 Hz (+/-1)", lambda i: 1.0 if (i%48)<24 else -1.0)
probe_wave("square 480 Hz (+/-1)", lambda i: 1.0 if (i%100)<50 else -1.0)
probe_wave("unipolar sq 480 Hz (1,0)", lambda i: 1.0 if (i%100)<50 else 0.0)
probe_wave("triangle 1000 Hz", lambda i: 1.0 - 4.0*abs(((i%48)/48.0) - 0.5))
probe_wave("sawtooth 1000 Hz", lambda i: 2.0*((i%48)/48.0) - 1.0)
probe_wave("2 sines (1k + 1.5k, 0.5 each)", lambda i: 0.5*math.sin(2*math.pi*1000*i/48000) + 0.5*math.sin(2*math.pi*1500*i/48000))
probe_wave("2 sines (1k + 3.7k, 0.5 each)", lambda i: 0.5*math.sin(2*math.pi*1000*i/48000) + 0.5*math.sin(2*math.pi*3700*i/48000))
probe_wave("3 sines (1k+2.3k+5.1k)", lambda i: (math.sin(2*math.pi*1000*i/48000)+math.sin(2*math.pi*2300*i/48000)+math.sin(2*math.pi*5100*i/48000))/3.0)
rng = random.Random(42)
wn = [rng.uniform(-1.0, 1.0) for _ in range(12000)]
probe_wave("uniform white noise [-1,1]", lambda i: wn[i])
gn = [max(-1.0, min(1.0, rng.gauss(0, 0.3))) for _ in range(12000)]
probe_wave("gaussian noise (std=0.3)", lambda i: gn[i])
# Wait: what about sign-flipped 0.7 wave? +1, -0.7, +0.7, -0.7 ...
probe_wave("1.0, 0.85, 0.85... (period 10)", lambda i: 1.0 if i%10==0 else 0.85)
probe_wave("1.0, 0.90, 0.90... (period 10)", lambda i: 1.0 if i%10==0 else 0.90)
probe_wave("1.0, 0.95, 0.95... (period 10)", lambda i: 1.0 if i%10==0 else 0.95)
probe_wave("0.5 + 0.5*cos(2pi*1k)", lambda i: 0.5 + 0.5*math.cos(2*math.pi*1000*i/48000))

print("\n=== 2. COMPARE 1000 Hz SINE vs DC AT bs=1 (exact S_dB trajectory) ===")
N = 4000
s_sin = array.array("f", [0.0] * (N * 2))
for i in range(N):
    v = math.sin(2*math.pi*1000.0*i/48000.0)
    s_sin[i*2] = v; s_sin[i*2+1] = v
o_sin = run_sat(s_sin, bs=1)
for n in range(12, N, 240): # sample at sine peaks (12, 36, ..., mod 48 == 12 -> sin=+1.0)
    x = s_sin[n*2]
    c3 = (c1*x - o_sin[n*2]) / (x**3)
    print(f"  sine1k n={n:4d}: S_dB={10*math.log10(c3/c3_max):+.6f}")
