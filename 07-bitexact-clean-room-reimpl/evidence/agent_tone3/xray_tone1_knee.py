import sys, json, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone1')
params = {int(p['id']): float(p['val']) for p in box['params']}
solo1 = [('Tone1', 14, 1.0)]
fs = 48000.0
f0 = 6000.0  # period = 8 -> ZERO cycle-length ripple in 512-sample blocks!!
w0 = 2*math.pi*f0/fs
thresh = params[30]  # -25.748336791992188

# 1. Measure EXACT static transfer curve g_oracle(L) at f0 = 6000 Hz, bs = 512, ar = 0 (NO AR ripple, NO block-cycle ripple!)
#    AND ALSO at bs = 1, ar = 0 (NO +0.1178 dB offset!)
print(f"=== 1. Exact static curve at f0=6000 Hz (thresh={thresh:.6f}, ratio=2.0, gmax=-6.0) ===")
# Note: for L=R=amp*sin(w0*n), RMS(L+R)/sqrt(2) = amp = in_pk! So lvl_db = in_pk_dB EXACTLY!
Nt = 24000
print(f"{'L_dB':>7s} {'L-T':>7s} | {'g(bs=1)':>10s} {'g(bs=512)':>10s} | {'dG(512-1)':>10s} | {'quad(4,2)':>10s} {'err(bs1)':>9s}")
def soft_knee(x, W):
    if x <= -0.5*W: return 0.0
    if x >= 0.5*W: return x
    t = x + 0.5*W
    return (t*t)/(2.0*W)

for L_10 in range(-320, -60, 10): # -32.0 to -7.0 step 1.0 dB
    L_db = L_10 * 0.1
    amp = 10.0**(L_db / 20.0)
    xs = array.array('f', [0.0]) * (Nt * 2)
    for n in range(Nt):
        v = amp * math.sin(w0 * n)
        xs[2*n] = v; xs[2*n+1] = v
    g_res = []
    for bs in [1, 512]:
        out = oracle.run_box('Tone1', xs, in_ch=2, block_size=bs, overrides=solo1 + [('Tone1', 27, f0), ('Tone1', 618, 0.0)])
        si = sum(xs[2*n]**2 for n in range(Nt-4096, Nt))
        so = sum(out[2*n]**2 for n in range(Nt-4096, Nt))
        g_res.append(10*math.log10(so/si))
    # Current quad(4,2) prediction
    cut = 0.5 * soft_knee(L_db - thresh, 4.0)
    clamped = 6.0 - soft_knee(6.0 - cut, 2.0)
    g_q = -clamped
    print(f"{L_db:7.2f} {L_db-thresh:+7.2f} | {g_res[0]:+10.5f} {g_res[1]:+10.5f} | {g_res[1]-g_res[0]:+10.5f} | {g_q:+10.5f} {g_q-g_res[0]:+9.5f}")
