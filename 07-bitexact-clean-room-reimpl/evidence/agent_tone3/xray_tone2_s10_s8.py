import sys, json, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone2')
params = {int(p['id']): float(p['val']) for p in box['params']}

cap25 = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v025_Poff'
x2 = oracle.read_f32(f'{cap25}/04_XTC.f32')
nf = len(x2) // 2

# 1. X-ray Tone2 Slot 10 (type=15, noAR, f0=206.55, Q=3.0, g=-2.56, R=2.5, T=-27.77) on system_sounds!
print("=== 1. Tone2 solo Slot 10 (noAR, f0=206.55 Hz, Q=3.0, g=-2.56, R=2.5, T=-27.77) ===")
off10 = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 10]
y10 = oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=0.25, overrides=off10)

# Compute exact BP(206.55, 3.0) on x_L, x_R, and L+R!
fs = 48000.0; f0 = params[14+100+3]; Q = params[14+100+4]; thresh = params[14+100+6]; gmax = params[14+100+2]; R = params[14+100+5]
w0 = 2*math.pi*f0/fs; al = math.sin(w0)/(2*Q); d = 1+al
b0 = al/d; b2 = -al/d; a1 = -2*math.cos(w0)/d; a2 = (1-al)/d
def run_bp(arr, stride=2, off=0):
    out = [0.0]*(len(arr)//stride); z1=z2=0.0
    for i in range(len(out)):
        xi = arr[i*stride+off]; yi = b0*xi + z1; z1 = -a1*yi + z2; z2 = b2*xi - a2*yi; out[i] = yi
    return out
bpL = run_bp(x2, 2, 0); bpR = run_bp(x2, 2, 1)

# Find blocks with largest gain reduction on Slot 10 and print rms_db, peak_db, g_ora_db!
print(f"Slot 10 params: f0={f0:.2f}, Q={Q:.2f}, gmax={gmax:.2f}, R={R:.2f}, T={thresh:.2f}")
print("blk   frame  | rms_dB  pk_dB  avg|sc| | g_ora_dB | g_hard(rms)  g_hard(pk)  g_hard(avg)")
for bi in range(4, nf//512):
    p = bi*512
    num = den = acc_sq = acc_abs = pk = 0.0
    for k in range(512):
        i = p + k
        sc = bpL[i] + bpR[i]
        acc_sq += sc*sc; acc_abs += abs(sc)
        if abs(sc) > pk: pk = abs(sc)
        num += (y10[2*i] - x2[2*i])*bpL[i] + (y10[2*i+1] - x2[2*i+1])*bpR[i]
        den += bpL[i]*bpL[i] + bpR[i]*bpR[i]
    if den < 1e-4: continue
    g_ora = 1.0 + num/den
    g_ora_db = 20*math.log10(max(g_ora, 1e-9))
    rms_db = 10*math.log10(acc_sq/512 + 1e-30) - 3.0103
    pk_db  = 20*math.log10(pk + 1e-30) - 6.0206
    avg_db = 20*math.log10(acc_abs/512 + 1e-30) - 3.0103
    sl = 1.0 - 1.0/R
    gh_rms = -min(abs(gmax), max(0.0, sl*(rms_db - thresh))) + 0.1178
    gh_pk  = -min(abs(gmax), max(0.0, sl*(pk_db  - thresh))) + 0.1178
    gh_avg = -min(abs(gmax), max(0.0, sl*(avg_db - thresh))) + 0.1178
    if bi in range(185, 205) or (g_ora_db < -1.0 and bi % 20 == 0):
        print(f"{bi:4d} {p:7d} | {rms_db:+6.1f} {pk_db:+6.1f}  {avg_db:+6.1f} | {g_ora_db:+8.4f} |   {gh_rms:+8.4f}   {gh_pk:+8.4f}   {gh_avg:+8.4f}")

# 2. X-ray Tone2 Slot 8 (type=17, upward low-shelf, v025 where SNR = 24.66 dB, max = 0.317!)
print("\n=== 2. Tone2 solo Slot 8 (type=17) at v025 (mvsc=0.25) vs v075 (mvsc=0.75) ===")
for p in box['params']:
    if p['id'] >= 500 and p['id'] < 616:
        if int(round(p['val'])) == 8 and 'target' in p['name'].lower():
            print("  Aux targeting Slot 8:", p)
# Print all active Aux records in Tone2!
for ai in range(10):
    ab = 514 + ai*10
    if ab in params and (int(round(params[ab])) & 2):
        print(f"  Aux {ai} (base={ab}): state={params[ab]}, target={params[ab+1]}, ptA={params[ab+2]}, ptB={params[ab+3]}, gB={params[ab+4]}, fB={params[ab+5]}, mEn={params[ab+6]}, ptM={params[ab+7]}, gM={params[ab+8]}, fM={params[ab+9]}")
