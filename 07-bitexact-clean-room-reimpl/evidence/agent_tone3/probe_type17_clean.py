import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8] + [('Tone2', 517, 0.0)]
fs = 48000.0; amp = 1e-5

# Put impulse at t = 16384 so any startup smoother is 100% settled!
N = 16384 + 1024
imp = array.array('f', [0.0]*(N*2))
imp[16384*2] = amp; imp[16384*2+1] = amp

print("=== Settled (t=16384) Tone2 Slot 8 (type=17, Aux OFF) across f0 and g (bs=512 AND bs=1) ===")
for f0, g in [(200.0, 12.0), (400.0, 12.0), (800.0, 12.0), (1600.0, 12.0), (400.0, 6.0), (400.0, 18.0), (400.0, 3.0), (400.0, -6.0)]:
    ovs = other_off + [('Tone2', 96, g), ('Tone2', 97, f0)]
    o5 = oracle.run_box('Tone2', imp, in_ch=2, block_size=512, mvsc=1.0, overrides=ovs)
    o1 = oracle.run_box('Tone2', imp, in_ch=2, block_size=1,   mvsc=1.0, overrides=ovs)
    h5 = [o5[(16384+i)*2]/amp for i in range(512)]
    h1 = [o1[(16384+i)*2]/amp for i in range(512)]
    p5 = h5[2]/h5[1] if abs(h5[1]) > 1e-9 else 0.0
    p1 = h1[2]/h1[1] if abs(h1[1]) > 1e-9 else 0.0
    fp5 = math.atan((1-p5)/(1+p5))*fs/math.pi if 0 < p5 < 1 else 0
    fp1 = math.atan((1-p1)/(1+p1))*fs/math.pi if 0 < p1 < 1 else 0
    # Measure exact gain at DC (sum h for 512) and at f0!
    def gat(h, f):
        w = 2*math.pi*f/fs
        return 20*math.log10(math.hypot(sum(h[k]*math.cos(w*k) for k in range(512)), -sum(h[k]*math.sin(w*k) for k in range(512))))
    G = 10**(g/20)
    print(f"  f0={f0:6.1f} g={g:+5.1f} (G={G:5.3f}) | bs512: h0={h5[0]:.6f} fp={fp5:7.2f} (fp*G/f0={fp5*G/f0:.3f}) |H(f0)|={gat(h5,f0):+6.2f} | bs1: h0={h1[0]:.6f} fp={fp1:7.2f} (fp*G/f0={fp1*G/f0:.3f})")

# Also verify Tone2 oracle vs captures across mvsc = 0.25, 0.50, 0.75, 1.00!
print("\n=== Verify Tone2 oracle vs system_sounds captures across mvsc ===")
for vtag, v in [("v025", 0.25), ("v050", 0.50), ("v075", 0.75), ("v100", 1.00)]:
    cap = f'/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_{vtag}_Poff'
    x2 = oracle.read_f32(f'{cap}/04_XTC.f32')
    y_ref = oracle.read_f32(f'{cap}/05_Tone2.f32')
    y_ora = oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=v)
    cmp = oracle.compare_f32(y_ref, y_ora)
    print(f"  {vtag} (mvsc={v:.2f}): oracle vs capture: diffs={cmp['diffs']}/{cmp['n']} max_abs={cmp['max_abs']:.3e} snr={cmp['snr_db']:.2f} dB")
