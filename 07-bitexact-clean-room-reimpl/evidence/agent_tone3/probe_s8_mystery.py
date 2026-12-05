import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0
other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]

# 1. Check Tone2 Slot 8 (mvsc=0.5, g_max=7.53 dB, f0=372.67 Hz) transfer function when dynamically pulled down to ~+3.5 dB!
# Put a -20 dBFS tone at 100 Hz (which pulls Slot 8 to ~+3.3 dB) + quiet probe at f_p = 40, 150, 250, 400, 600, 1000, 2000 Hz!
Ns = 24000; M = 12000
Al = 10.0 ** (-20.0 / 20.0); Ap = 1e-4
print("=== 1. Tone2 Slot 8 (mvsc=0.5, g_max=7.53, f0=372.67) TF when compressed to ~+3.3 dB by -20 dBFS @ 100 Hz ===")
for fp in [40.0, 160.0, 240.0, 360.0, 500.0, 720.0, 1000.0, 2000.0]:
    s = array.array('f', [0.0]*(Ns*2))
    for i in range(Ns):
        v = Al * math.sin(2*math.pi*100.0*i/fs) + Ap * math.sin(2*math.pi*fp*i/fs)
        s[i*2] = v; s[i*2+1] = v
    o8 = oracle.run_box('Tone2', s, in_ch=2, block_size=512, mvsc=0.50, overrides=other_off)
    start = Ns - M
    re_o=im_o=re_i=im_i=0.0
    for k in range(M):
        ang = 2*math.pi*fp*(start+k)/fs; c, sn = math.cos(ang), math.sin(ang)
        re_o += o8[(start+k)*2]*c; im_o += o8[(start+k)*2]*sn
        re_i += s[(start+k)*2]*c;  im_i += s[(start+k)*2]*sn
    gdB = 20*math.log10(math.hypot(re_o, im_o)/math.hypot(re_i, im_i))
    # Compare with Model A (moving pole: fz=2*f0, fp=2*f0/G) vs Model B (fixed pole at 2*f0/G_max, parallel LP!)
    G_cur = 10**(3.45/20.0); G_max = 10**(7.5338/20.0); f0 = 372.671
    # Model A: |H(f)| = sqrt((f^2 + (2*f0)^2) / (f^2 + (2*f0/G_cur)^2))
    gA = 10*math.log10((fp**2 + (2*f0)**2) / (fp**2 + (2*f0/G_cur)**2))
    # Model B: fixed pole fp_fix = 2*f0/G_max, H(s) = 1 + (G_cur - 1) * (fp_fix / (j*f + fp_fix))
    #   = (j*f + G_cur*fp_fix) / (j*f + fp_fix)
    fp_fix = 2*f0 / G_max
    gB = 10*math.log10((fp**2 + (G_cur*fp_fix)**2) / (fp**2 + fp_fix**2))
    # Model C: fixed pole at f0, H(s) = (j*f + G_cur*f0)/(j*f + f0)
    gC = 10*math.log10((fp**2 + (G_cur*f0)**2) / (fp**2 + f0**2))
    print(f"  fp={fp:6.1f} Hz: obs={gdB:+6.3f} dB | A(move_p)={gA:+6.3f} | B(fix_p_max)={gB:+6.3f} | C(fix_f0)={gC:+6.3f}")

# 2. Check what is playing at blk 288, 299, 818 vs blk 9, 443, 968 in 04_XTC.f32!
cap = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff'
x2 = oracle.read_f32(f'{cap}/04_XTC.f32')
print("\n=== 2. Signal properties at Slot 8 worst blocks in 04_XTC.f32 ===")
for b in [9, 188, 288, 298, 299, 443, 818, 968]:
    s = b*512; e = s+512
    # compute L+R vs L-R RMS, and low-freq (<372Hz) vs mid-freq (372..1000Hz) energy of L+R!
    p_sum = sum((x2[2*i]+x2[2*i+1])**2 for i in range(s, e))/512
    p_dif = sum((x2[2*i]-x2[2*i+1])**2 for i in range(s, e))/512
    # rough DFT power in bins 1..4 (93..375Hz) vs 5..12 (468..1125Hz)
    e_lo = e_hi = 0.0
    for k in range(1, 20):
        re = sum((x2[2*(s+n)]+x2[2*(s+n)+1])*math.cos(2*math.pi*k*n/512) for n in range(512))
        im = sum((x2[2*(s+n)]+x2[2*(s+n)+1])*math.sin(2*math.pi*k*n/512) for n in range(512))
        p = (re*re + im*im)/(512*512)
        if k <= 4: e_lo += p
        else:      e_hi += p
    print(f"  blk {b:4d}: L+R={10*math.log10(p_sum+1e-20):+6.2f}dB  L-R={10*math.log10(p_dif+1e-20):+6.2f}dB  lo(<375Hz)={10*math.log10(e_lo+1e-20):+6.2f}  hi(>468Hz)={10*math.log10(e_hi+1e-20):+6.2f}")
