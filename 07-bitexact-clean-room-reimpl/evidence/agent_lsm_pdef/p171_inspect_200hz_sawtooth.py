"""Probe 171: Expose the EXACT cause of the 200Hz sawtooth (b=6,14,18,21) via FastRel/Attack/amp/freq sweeps!"""
import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl"); import oracle

fs = 48000.0; BS = 256; N = 8192
ov_v0 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,1.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]
ov_00 = [("LSM",1048580,0.0),("LSM",1048581,0.0),("LSM",1048582,0.0),("LSM",1048583,0.0),("LSM",1048584,0.0),("LSM",1048587,0.0)]

def find_resets(freq, amp, ex):
    x = array.array("f", [0.0]*(4*N))
    for i in range(512, N): x[4*i+0] = amp * math.sin(2*math.pi*freq*(i-512)/fs)
    y0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_00)[0::4]
    y  = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_v0+ex)[0::4]
    gs = []
    for b in range(2, N//BS):
        n=d=0.0; base=b*BS
        for k in range(180,256): u=y0[base+k]; n+=y[base+k]*u; d+=u*u
        gs.append(n/d if d>1e-10 else 1.0)
    resets = [(b+2, round(gs[b], 5)) for b in range(1, len(gs)) if gs[b] < gs[b-1] - 0.0005]
    return resets, gs

print("=== 1. Sweep FastReleaseTime on 200Hz@0.65 ===")
for fr in [20.0, 50.0, 100.0, 200.0, 500.0, 2000.0, 10000.0]:
    rs, gs = find_resets(200.0, 0.65, [("LSM", 1048577, fr)])
    print(f"  FastRel={fr:7.1f}ms: resets={rs[:10]}")

print("\n=== 2. Sweep amp on 200Hz (FastRel=200ms) ===")
for amp in [0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.00]:
    rs, gs = find_resets(200.0, amp, [])
    print(f"  amp={amp:4.2f}: resets={rs[:10]}")

print("\n=== 3. Sweep freq = 187.5Hz (exact 1.0 cycle per 256 samp!), 200Hz, 225Hz, 250Hz, 300Hz, 375Hz! ===")
# 187.5 Hz = 48000 / 256 -> IDENTICAL phase on EVERY SINGLE 256-sample block!!
for freq in [187.5, 200.0, 225.0, 250.0, 300.0, 375.0]:
    rs, gs = find_resets(freq, 0.65, [])
    print(f"  f={freq:6.1f}Hz: g[3..14]={[round(v,4) for v in gs[1:13]]}")

print("\n=== 4. Sweep LookAhead (1048592) & AttackTime (1048593) on 200Hz@0.65 ===")
for label, ex in [
    ("LookAhead=0ms",   [("LSM", 1048592, 0.0)]),
    ("LookAhead=0.67ms",[]),
    ("LookAhead=2ms",   [("LSM", 1048592, 2.0)]),
    ("Attack=1ms",      [("LSM", 1048593, 1.0)]),
    ("Attack=5ms",      [("LSM", 1048593, 5.0)]),
]:
    rs, gs = find_resets(200.0, 0.65, ex)
    print(f"  {label:18s}: resets={rs[:8]}")
