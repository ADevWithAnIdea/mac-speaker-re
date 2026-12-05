import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box_hf = "ControlFreakHF"
c1 = u2f(0x3f818043)
c3 = u2f(0x3e1d1a7f)

def find_sf(x_in, y_ref, b, sf_hint):
    u0 = f2u(sf_hint)
    i0, i1 = b * 1024, (b + 1) * 1024
    best_u, best_nd = u0, 9999
    for du in range(-10, 11):
        sf = u2f(u0 + du)
        inv_sf = f32(1.0 / sf)
        nd = 0
        for i in range(i0, i1):
            u = f32(x_in[i] * sf)
            if u > 2.965: u = f32(2.965)
            elif u < -2.965: u = f32(-2.965)
            w = f32(f32(f32(-c3 * u) * u + c1) * u)
            if f32(w * inv_sf) != y_ref[i]: nd += 1
        if nd < best_nd:
            best_nd, best_u = nd, u0 + du
            if best_nd == 0: break
    return best_u, best_nd

scratch = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk")
hf_sym = array.array("f"); hf_sym.frombytes((scratch / "hf_sym_193.f32").read_bytes())
ref_sym = array.array("f"); ref_sym.frombytes((scratch / "ref_sym_193.f32").read_bytes())

for b, hint in [(158, u2f(0x3f170ff5)), (186, u2f(0x3f102fe7))]:
    u, nd = find_sf(hf_sym, ref_sym, b, hint)
    print(f"hf_sym blk {b}: model={hex(f2u(hint))}  oracle={hex(u)} (du={u-f2u(hint):+d}, nd={nd})")

# ALSO test extreme L != R: L = 0.5*sin(200) + 0.01*sin(10k), R = 0.1*sin(200) + 0.01*sin(10k)!
M = 60 * 512
L = array.array("f", [0.0] * (M * 2))
for i in range(M):
    s200 = math.sin(2*math.pi*200.0*i/48000.0)
    s10k = math.sin(2*math.pi*10000.0*i/48000.0)
    L[2*i]   = f32(0.5 * s200 + 0.01 * s10k)
    L[2*i+1] = f32(0.1 * s200 + 0.01 * s10k)
ref = oracle.run_box(box_hf, L, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
# Find sf on blk 55!
i0, i1 = 55 * 1024, 56 * 1024
best_i = max(range(i0, i1), key=lambda i: abs(L[i]))
x, y = L[best_i], ref[best_i]
sf_est = math.sqrt((c1 - y / x) / (c3 * x * x))
u_ref, nd = find_sf(L, ref, 55, sf_est)
D_ref = 40.0 * math.log10(u2f(u_ref) / (1.0 + 1e-6)) - 30.0

# Compare against:
# (1) Energy RMS sum: sqrt((eL + eR)/(2n)) -> rms_full = sqrt((0.25+0.01)/4) = 0.25495, rms_bp = 0.01*0.898/sqrt(2) = 0.00635 -> ratio = 0.024906 -> -32.074 dB
# (2) Mean of RMS: 0.5*(rms_L + rms_R) -> rms_full = 0.5*(0.5+0.1)/sqrt(2) = 0.21213, rms_bp = 0.00635 -> ratio = 0.029933 -> -30.477 dB
# (3) Mean of ratios: 0.5*(rb_L/rf_L + rb_R/rf_R) -> 0.5*(0.018+0.090) = 0.054 -> -25.35 dB
# (4) Max of RMS: max(rms_L, rms_R) -> 0.35355 -> ratio = 0.01796 -> -34.91 dB
print(f"\nExtreme L!=R blk 55: D_oracle = {D_ref:.6f} dB (u={hex(u_ref)}, nd={nd})")
print(f"  Predicted: energy_RMS = -32.074 dB | mean_RMS = -30.477 dB | mean_ratio = -25.35 dB | max_RMS = -34.91 dB")

# AND TEST: what if L and R are filtered by SEPARATE or SAME vDSP_biquadm when L != R?!
# Wait: compare blk 186 of system_sounds with (L, R) vs (R, L) SWAPPED!!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
hf_lr = oracle.interleave([chs[2][:193*512], chs[3][:193*512]])
hf_rl = oracle.interleave([chs[3][:193*512], chs[2][:193*512]])
r_lr = oracle.run_box(box_hf, hf_lr, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
r_rl = oracle.run_box(box_hf, hf_rl, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
# Check if r_lr[ch0] == r_rl[ch1] on blocks 186, 187, 188!
for b in [186, 187, 188]:
    nd_sw = sum(1 for i in range(b*512, (b+1)*512) if r_lr[2*i] != r_rl[2*i+1])
    print(f"  Swap L/R check blk {b}: diffs = {nd_sw}/512")
