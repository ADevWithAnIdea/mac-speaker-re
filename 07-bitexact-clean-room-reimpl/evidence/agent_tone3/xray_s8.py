import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

cap = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff'
x2 = oracle.read_f32(f'{cap}/04_XTC.f32')[:300000*2]
other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]
y8 = oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.50, overrides=other_off)

# Compare L and R of x2 and y8 at blk 9, 188, 288, 298, 299, 443!
# AND fit the best static 1st-order shelf gain g_db in [0..8 dB] on each block to see:
# (a) what g_ora is on that block, (b) what SNR our 1st-order shelf gets when given exact g_ora!
fs = 48000.0; f0 = 372.671; K = 2.0 * math.tan(math.pi * f0 / fs)

# Also compute LP2(f0) filtered L+R RMS on each block!
K2 = math.tan(math.pi * f0 / fs); d2 = 1 + math.sqrt(2)*K2 + K2*K2
lp_b0 = K2*K2/d2; lp_b1 = 2*lp_b0; lp_b2 = lp_b0; lp_a1 = 2*(K2*K2-1)/d2; lp_a2 = (1 - math.sqrt(2)*K2 + K2*K2)/d2
nf = len(x2)//2
sc = [0.0]*nf
z1 = z2 = 0.0
for i in range(nf):
    u = x2[2*i] + x2[2*i+1]
    y = lp_b0*u + z1; z1 = lp_b1*u - lp_a1*y + z2; z2 = lp_b2*u - lp_a2*y
    sc[i] = y

print("=== X-ray of Tone2 Slot 8 (mvsc=0.5, g_max=7.53, f0=372.67, T=-14.70, R=2.5) ===")
for b in [8, 9, 10, 187, 188, 189, 287, 288, 289, 297, 298, 299, 300, 442, 443, 444]:
    # Simulate 1st-order shelf over blocks [b-2 .. b] for g_db in 0..8 step 0.25, evaluate SNR on block b!
    s0 = max(0, (b-2)*512); s = b*512; e = (b+1)*512
    best_err = 1e9; best_g = 0.0; sig_p = 0.0
    for i in range(s, e): sig_p += y8[2*i]**2 + y8[2*i+1]**2
    for gi in range(0, 33):
        gd = gi * 0.25
        G = 10**(gd/20.0); Kp = K/G; d = 1+Kp
        b0 = (1+K)/d; b1 = (K-1)/d; a1 = (Kp-1)/d
        zL = zR = 0.0; er = 0.0
        for i in range(s0, e):
            yL = b0*x2[2*i] + zL; zL = b1*x2[2*i] - a1*yL
            yR = b0*x2[2*i+1] + zR; zR = b1*x2[2*i+1] - a1*yR
            if i >= s:
                er += (yL - y8[2*i])**2 + (yR - y8[2*i+1])**2
        if er < best_err: best_err, best_g = er, gd
    snr_b = 10*math.log10(sig_p / (best_err + 1e-20))
    # Compute sc RMS (with -3.01 dB cal) AND peak of |sc| (with -6.02 dB cal) on block b!
    sc_rms_db = 10*math.log10(sum(sc[i]**2 for i in range(s, e))/512 + 1e-20) - 3.0103
    sc_pk_db  = 20*math.log10(max(abs(sc[i]) for i in range(s, e)) + 1e-20) - 6.0206
    # Expected g from sc_rms_db and sc_pk_db (slope=0.6, T=-14.70):
    g_rms = min(7.53, max(0.0, 0.6*(-14.6952 - sc_rms_db)))
    g_pk  = min(7.53, max(0.0, 0.6*(-14.6952 - sc_pk_db)))
    print(f"  blk {b:4d}: BEST_g_ora={best_g:4.2f}dB (fit_SNR={snr_b:5.1f}dB) | sc_rms={sc_rms_db:+6.2f}(->g={g_rms:4.2f}) | sc_pk={sc_pk_db:+6.2f}(->g={g_pk:4.2f})")
