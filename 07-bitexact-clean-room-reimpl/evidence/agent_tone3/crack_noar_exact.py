import sys, json, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

solo1 = [('Tone1', 14, 1.0)]
fs = 48000.0

# Test 1: Is noAR a sample-rate |sc| (or sc^2) detector with ZERO smoothing, or a fast 1-pole, or a 1-block detector?
# Probe with a SINGLE SHORT BURST of 1000 Hz vs 6000 Hz vs 12000 Hz, AND a DC/square wave at 6000 Hz vs sine at 6000 Hz!
# Wait: on a SQUARE WAVE (+-amp) at 6000 Hz vs a SINE WAVE (+-amp) at 6000 Hz (at f0 = 6000 Hz, BP turns square wave into sine wave of amp = 4/pi * amp!)
# BETTER: Probe f0 = 12000 Hz with a SINE AT 12000 Hz at TWO PHASES:
#   Phase 0: sin(pi/2 * n) = [0, 1, 0, -1, ...]  -> |x| = [0, 1, 0, 1, ...] (mean |x| = 0.5, mean x^2 = 0.5!)
#   Phase pi/4: sin(pi/2 * n + pi/4) = [0.707, 0.707, -0.707, -0.707, ...] -> |x| = CONSTANT 0.7071 (mean |x| = 0.7071, mean x^2 = 0.5!)
# GENIUS TEST!! BOTH HAVE IDENTICAL RMS (0.7071) AND IDENTICAL FREQUENCY (12000 Hz),
# ONLY THEIR SAMPLE-BY-SAMPLE |x[n]| DISTRIBUTION DIFFERS!!
print("=== GENIUS PHASE TEST AT f0 = 12000 Hz (L_rms = -20 dB, bs = 512, ar = 0 vs ar = 1) ===")
f0 = 12000.0; w0 = 2*math.pi*f0/fs
Nt = 24000
amp = 10.0**(-20.0 / 20.0)
for ph_name, ph in [("phase=0    (0, 1, 0,-1)", 0.0), ("phase=pi/8 (0.38, 0.92)", math.pi/8), ("phase=pi/4 (0.707 const!)", math.pi/4)]:
    xs = array.array('f', [0.0]) * (Nt * 2)
    for n in range(Nt):
        v = amp * math.sin(w0 * n + ph)
        xs[2*n] = v; xs[2*n+1] = v
    r = []
    for ar in [0.0, 1.0]:
        out = oracle.run_box('Tone1', xs, in_ch=2, block_size=512, overrides=solo1 + [('Tone1', 27, f0), ('Tone1', 618, ar)])
        si = sum(xs[2*n]**2 for n in range(Nt-4096, Nt))
        so = sum(out[2*n]**2 for n in range(Nt-4096, Nt))
        r.append(10*math.log10(so/si))
    print(f"  {ph_name:28s}: noAR = {r[0]:+9.5f} dB  |  AR = {r[1]:+9.5f} dB")
