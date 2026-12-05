import array, ctypes, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk"
# Load 08_Tone3.f32 ch2/3 (HF input)
with open(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "08_Tone3.f32", "rb") as f:
    raw = array.array("f"); raw.frombytes(f.read())
n_frames = len(raw) // 4
hf_in = array.array("f", [0.0] * (n_frames * 2))
for i in range(n_frames):
    hf_in[2*i] = raw[4*i + 2]
    hf_in[2*i+1] = raw[4*i + 3]

box = "ControlFreakHF"
ov = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 1), (box, 17, 40.0), (box, 19, 0.0)]
# Check if cached ref exists, else generate
import os
ref_path = f"{SCRATCH}/ref_hf_sat1_de0.f32"
if not os.path.exists(ref_path):
    ref = oracle.run_box(box, hf_in, 2, block_size=512, overrides=ov)
    with open(ref_path, "wb") as f: ref.tofile(f)
else:
    with open(ref_path, "rb") as f:
        ref = array.array("f"); ref.frombytes(f.read())

# Also save hf_in to scratch for fast C testing
with open(f"{SCRATCH}/hf_in_syssounds.f32", "wb") as f:
    hf_in.tofile(f)

rms = math.sqrt(sum(v*v for v in ref) / len(ref))
pk = max(abs(v) for v in ref)
print(f"HF sat_only os=1 de=0 ref: len={len(ref)}, rms={rms:.6f}, pk={pk:.6f}")

# Run current stage09_cfrk.py on hf_in with os=1, de=0, lim=0
from stages import stage09_cfrk
out = stage09_cfrk.process_cfrk(hf_in, n_frames, is_hf=True, enable_limiter=False, os_mode=1, de_gain_db=0.0, block_size=512)
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def ulp(a, b):
    ua, ub = f2u(a), f2u(b)
    ia = (0x80000000 - ua) if (ua & 0x80000000) else ua
    ib = (0x80000000 - ub) if (ub & 0x80000000) else ub
    return abs(ia - ib)

diffs = 0; max_e = 0.0; sse = 0.0; max_u = 0; u_hist = {0:0, 1:0, 2:0, 3:0, 4:0, 99:0}
worst = []
for i in range(len(ref)):
    e = abs(out[i] - ref[i])
    sse += e*e
    if e > max_e: max_e = e
    u = ulp(out[i], ref[i])
    if u > 0: diffs += 1
    if u > max_u: max_u = u
    if u <= 4: u_hist[u] += 1
    else: u_hist[99] += 1
    if e > 5e-9 and len(worst) < 10:
        worst.append((i//2, i%2, ref[i], out[i], out[i]-ref[i], u))
snr = 10*math.log10(sum(v*v for v in ref)/sse)
print(f"Current stage09 (double convD): diffs={diffs}/{len(ref)}, max_e={max_e:.3e}, SNR={snr:.2f} dB, max_u={max_u}")
print(f"ULP hist (0,1,2,3,4,>4): {u_hist}")
for w in worst[:5]:
    print(f"  fr={w[0]} ch={w[1]}: ref={w[2]:+.7f} out={w[3]:+.7f} diff={w[4]:+.3e} ulp={w[5]}")
