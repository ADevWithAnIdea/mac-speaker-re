import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0; f0 = 574.7650146484375

# 1. Pin down EXACT soft-knee & threshold calibration of type=15 (p618=0, bs=512)!
# Compare exact sine peak vs mean(|L+R|) = (2/pi) * 2 * A_peak = (4/pi) * A_peak!
# Note: 20*log10(4/pi) = +2.098 dB!  20*log10(2/pi) = -3.922 dB!  20*log10(sqrt(2)) = +3.010 dB!
# Look at our previous table for bs=1 (no +0.118 offset), T = -25.7483 dB, R = 2.0, g = -6.0:
#   peak=-27.0 -> 0.0000 dB
#   peak=-26.5 -> -0.0763 dB
#   peak=-24.0 -> -0.7973 dB
#   peak=-22.0 -> -1.8617 dB
#   peak=-20.0 -> -2.7563 dB
#   peak=-18.0 -> -3.8715 dB
#   peak=-16.0 -> -4.8798 dB
#   peak=-12.0 -> -5.9857 dB
# CHECK: at peak=-18.0 dBFS: linear gain reduction = -3.8715 dB -> implies excess above T = 3.8715 / 0.5 = 7.743 dB!
# -> Effective threshold in terms of L=R sine peak = -18.0 - 7.743 = -25.743 dBFS!!
# WAIT A SECOND!! T = -25.7483 dB!!
# THAT MEANS FOR L==R SINE OF PEAK A: THE DETECTED LEVEL IN dB EQUALS 20*log10(A) TO 0.005 dB!!
# Check: (L + R) / 2 has peak A, mean(|(L+R)/2|) = (2/pi)*A -> times (pi/2) = A!
# OR: mean(|L+R|) = (4/pi)*A (+2.10 dB), wait: RMS(L+R) = sqrt(2)*A (+3.01 dB), RMS((L+R)/2) = A/sqrt(2) (-3.01 dB)!
# WAIT: Why did L==R sine of peak A have detected level = 20*log10(A) (NOT A/sqrt(2) and NOT 2*A/sqrt(2))?!
# CHECK: L+R has amplitude 2*A -> mean(|L+R|) = (4/pi)*A = 1.273*A (+2.10 dB);
#        RMS(L+R)/sqrt(2) = A (0.00 dB)!! Wait: RMS((L+R)/sqrt(2)) = A!
#        OR: mean(|L+R|) * (pi/4) = A? No! What about a SQUARE wave vs SINE wave at f0 (bandpassed, so only fundamental survives!)
#        Wait: a 1-channel sine (L=A, R=0) gave -2.71 dB at L=-14 dBFS, SAME as L=R=-20 dBFS!
#        That proves the mono sum is (L + R), and for L=R=A, L+R has peak 2*A, RMS sqrt(2)*A (+3.01 dB), mean-abs (4/pi)*A (+2.10 dB)!
#        WAIT: If T = -25.7483 dB and L=R=-18 dBFS gave -3.87 dB (excess = 7.74 dB -> detected = -18.00 dB):
#        THEN the sidechain gain is 0.5 * (L + R) with PEAK detection (0.00 dB), OR (L + R) * 0.5 * sqrt(2) with RMS, OR (L+R) * something!
# Let's test! Compare a SINE at f0 vs a 50%-duty BURST or 3-tone (in-band) vs varying RATIO R = 1.5, 2.0, 4.0, 10.0!
print("=== 1. Check ratio R = 1.5, 2.0, 4.0, 10.0 at peak=-20, -24, -26, -28 dBFS (bs=512, p618=0) ===")
Ns = 16384
for R in [1.5, 2.0, 4.0, 10.0]:
    row = []
    for lvl in [-28, -26, -24, -22, -20, -18]:
        A = 10.0 ** (lvl / 20.0)
        s = array.array('f', [0.0]*(Ns*2))
        for i in range(Ns):
            v = A * math.sin(2*math.pi*f0*i/fs)
            s[i*2] = v; s[i*2+1] = v
        o = oracle.run_box('Tone1', s, in_ch=2, block_size=512,
                           overrides=[('Tone1', 14, 1.0), ('Tone1', 29, R), ('Tone1', 618, 0.0)])
        pin = sum(s[i*2]**2 for i in range(10000, Ns))
        po  = sum(o[i*2]**2 for i in range(10000, Ns))
        row.append(f"{lvl}:{10*math.log10(po/pin):+6.3f}")
    print(f"  R={R:4.1f} (slope={-(1-1/R):.3f}): " + " | ".join(row))

# 2. Check Tone1 on REAL AUDIO (system_sounds_v075_Poff: 02_VirtBass.f32 -> 03_Tone1.f32)!
# First check how much Tone1 Slot 1 actually changes the audio vs Slot 0 HP3 alone!
cap = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff'
x2 = oracle.read_f32(f'{cap}/02_VirtBass.f32')
y_ref = oracle.read_f32(f'{cap}/03_Tone1.f32')
# Run oracle Tone1 with Slot 1 disabled (only Slot 0 HP3) on x2 to see how much Slot 1 does!
y_hp3_only = oracle.run_box('Tone1', x2, in_ch=2, block_size=512, overrides=[('Tone1', 24, 1.0)])
y_ora_full = oracle.run_box('Tone1', x2, in_ch=2, block_size=512)
print("\n=== 2. Tone1 on system_sounds_v075_Poff (613,134 frames) ===")
print("  oracle(full) vs capture 03_Tone1.f32:", oracle.compare_f32(y_ref, y_ora_full))
print("  HP3-only     vs capture 03_Tone1.f32:", oracle.compare_f32(y_ref, y_hp3_only))
# Also check steady-state [1921*2:]
print("  oracle(full) vs capture [1921:]:     ", oracle.compare_f32(y_ref[1921*2:], y_ora_full[1921*2:]))
