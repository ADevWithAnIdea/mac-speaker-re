import sys, json, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone1')
params = {int(p['id']): float(p['val']) for p in box['params']}
print("Tone1 active params:")
for p in box['params']:
    if p['id'] < 40 or (610 <= p['id'] <= 630):
        print(f"  p{p['id']:3d} ({p['name']:24s}) = {p['val']}")

# Slot 0 is HP3 (state=p14), Slot 1 is type=15 (state=p24, f0=p27, Q=p28, g=p26, ratio=p29, thresh=p30)
f0 = params[27]; Q = params[28]; gmax = params[26]; ratio = params[29]; thresh = params[30]
print(f"\nSlot 1: f0={f0}, Q={Q}, gmax={gmax}, ratio={ratio}, thresh={thresh}, att={params[616]}, rel={params[617]}, ar_en={params[618]}")
solo1 = [('Tone1', 14, 1.0)]  # disable Slot 0 HP3!

# =========================================================================
# TEST 1: Quiet impulse response across bs = 1, 2, 3, 4, 5, 7, 8, 16, 64, 512!
# =========================================================================
print("\n=== TEST 1: Quiet impulse (amp=1e-4 after 4096 warmup) across bs ===")
N = 4096 + 512
imp = array.array('f', [0.0]) * (N * 2)
imp[4096*2] = 1e-4; imp[4096*2 + 1] = 1e-4
for bs in [1, 2, 3, 4, 5, 7, 8, 16, 64, 512]:
    out = oracle.run_box('Tone1', imp, in_ch=2, block_size=bs, overrides=solo1)
    h = [out[(4096+i)*2] / 1e-4 for i in range(64)]
    # Compute DFT gain at f0 and at DC and at Nyquist!
    w0 = 2*math.pi*f0/48000.0
    # Wait: use 512 samples for DFT at f0
    h512 = [out[(4096+i)*2] / 1e-4 for i in range(512)]
    re = sum(h512[n]*math.cos(w0*n) for n in range(512))
    im = sum(-h512[n]*math.sin(w0*n) for n in range(512))
    mag_db = 20*math.log10(math.hypot(re, im))
    print(f"  bs={bs:3d}: h[0]={h[0]:.9f} h[1]={h[1]:+.3e} h[2]={h[2]:+.3e} | |H(f0)|={mag_db:+.6f} dB")

# =========================================================================
# TEST 2: Steady-state static gain curve g(L_dBFS) at f = f0 (bs=1 vs bs=512, ar=1 vs ar=0)!
# =========================================================================
print("\n=== TEST 2: Steady-state gain(f0) vs input sine peak amplitude (dBFS) ===")
fs = 48000.0
w0 = 2*math.pi*f0/fs
N2 = 48000  # 1.0 sec steady state!
amps_db = [-50, -35, -30, -28, -26, -25, -24, -22, -20, -18, -16, -14, -12, -10, -6, 0]
print(f"{'in_pk_dB':>8s} {'rms_L+R':>8s} | {'bs=512 ar=1':>11s} {'bs=1 ar=1':>11s} {'bs=512 ar=0':>11s} {'bs=1 ar=0':>11s}")
for db in amps_db:
    amp = 10.0**(db / 20.0)
    x = array.array('f', [0.0]) * (N2 * 2)
    for n in range(N2):
        v = amp * math.sin(w0 * n)
        x[2*n] = v; x[2*n+1] = v
    res = []
    for bs, ar in [(512, 1.0), (1, 1.0), (512, 0.0), (1, 0.0)]:
        if bs == 1 and db not in (-50, -30, -26, -24, -20, -14, -10, 0):
            res.append(float('nan'))
            continue
        out = oracle.run_box('Tone1', x, in_ch=2, block_size=bs, overrides=solo1 + [('Tone1', 618, ar)])
        # Measure RMS over last 8192 samples (well past 100ms attack!)
        s_in = sum(x[2*n]**2 for n in range(N2-8192, N2))
        s_out = sum(out[2*n]**2 for n in range(N2-8192, N2))
        res.append(10*math.log10(s_out / s_in))
    # Note: for L=R=amp*sin(w0*n), RMS(L) = amp/sqrt(2) = db - 3.0103 dB, RMS(L+R) = 2*amp/sqrt(2) = db + 3.0103 dB,
    # RMS(0.5*(L+R)) = db - 3.0103 dB!
    print(f"{db:8.1f} {db-3.0103:8.2f} | {res[0]:+11.6f} {res[1]:+11.6f} {res[2]:+11.6f} {res[3]:+11.6f}")
