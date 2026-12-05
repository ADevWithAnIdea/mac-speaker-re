import sys, os, json, array, math, ctypes
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
from stages.stage08_tone3 import Stage08Tone3

# Load system_sounds 07_Comp.f32 (input to Tone3) and 08_Tone3.f32 (oracle output)
cap = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff'
x_raw = array.array('f'); x_raw.frombytes(open(f'{cap}/07_Comp.f32', 'rb').read())
y_ref = array.array('f'); y_ref.frombytes(open(f'{cap}/08_Tone3.f32', 'rb').read())
n_frames = len(x_raw) // 4
print(f"Loaded system_sounds: {n_frames} frames ({len(x_raw)} samples)")

st = Stage08Tone3()
y_cur = st.process(x_raw, block_size=512)

def snr_ch(a, b, start=0, end=None):
    if end is None: end = len(a) // 4
    res = []
    for c in range(4):
        sig = 0.0; err = 0.0; mx = 0.0; diffs = 0
        for i in range(start, end):
            av = a[i*4 + c]; bv = b[i*4 + c]
            sig += bv * bv
            d = abs(av - bv)
            err += d * d
            if d > mx: mx = d
            if av != bv: diffs += 1
        s = 10*math.log10(sig / err) if err > 0 else float('inf')
        res.append((s, mx, diffs))
    return res

print("Current stage08_tone3 (frames 0..end):")
for c, (s, mx, d) in enumerate(snr_ch(y_cur, y_ref, 0, n_frames)):
    print(f"  ch{c}: SNR={s:7.2f} dB  max_abs={mx:.3e}  diffs={d}/{n_frames}")

print("Current stage08_tone3 (frames 2048..end, excluding 1920-sample startup):")
for c, (s, mx, d) in enumerate(snr_ch(y_cur, y_ref, 2048, n_frames)):
    print(f"  ch{c}: SNR={s:7.2f} dB  max_abs={mx:.3e}  diffs={d}/{n_frames-2048}")

# Now test substituting exact 0-ULP peaking coeffs + LP4 +1 ULP to see per-type contribution!
sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
pk20 = json.load(open(f'{sc}/all20_peaking_exact.json'))
print("pk20 keys sample:", list(pk20[0].keys()) if isinstance(pk20, list) else list(pk20.keys())[:5])
