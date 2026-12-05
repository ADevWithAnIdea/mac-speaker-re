import array, ctypes, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

box_hf = "ControlFreakHF"
c1 = u2f(0x3f818043)
c3 = u2f(0x3e1d1a7f)

def eval_block_nd(x_in, y_ref, b, sf):
    inv_sf = f32(1.0 / sf)
    i0, i1 = b * 1024, (b + 1) * 1024
    nd = 0
    for i in range(i0, i1):
        u = f32(x_in[i] * sf)
        if u > 2.965: u = f32(2.965)
        elif u < -2.965: u = f32(-2.965)
        w = f32(f32(f32(-c3 * u) * u + c1) * u)
        if f32(w * inv_sf) != y_ref[i]: nd += 1
    return nd

def find_exact_sf(x_in, y_ref, b):
    i0, i1 = b * 1024, (b + 1) * 1024
    best_i = max(range(i0, i1), key=lambda i: abs(x_in[i]))
    x, y = x_in[best_i], y_ref[best_i]
    val = (c1 - y / x) / (c3 * x * x)
    sf_est = math.sqrt(max(val, 0.01))
    u0 = f2u(sf_est)
    best_u, best_nd = u0, 9999
    for du in range(-100, 101):
        nd = eval_block_nd(x_in, y_ref, b, u2f(u0 + du))
        if nd < best_nd:
            best_nd, best_u = nd, u0 + du
            if best_nd == 0: break
    return best_u, best_nd

print("=== TEST A: L = 200Hz(0.5) + 10kHz(0.01), R = 200Hz(0.5) + 10kHz(0.0) (ASYMMETRIC L != R!) ===")
M = 50 * 512
L = array.array("f", [0.0] * (M * 2))
for i in range(M):
    lo = 0.5 * math.sin(2*math.pi*200.0*i/48000.0)
    hi = 0.015 * math.sin(2*math.pi*10000.0*i/48000.0)
    L[2*i] = f32(lo + hi)
    L[2*i+1] = f32(lo)
ref = oracle.run_box(box_hf, L, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
u_ref, nd_ref = find_exact_sf(L, ref, 45)
D_ref = 40.0 * math.log10(u2f(u_ref) / (1.0 + 1e-6)) - 30.0
# Compare against (a) sqrt((eL+eR)/(2n)) -> rms_bp / sqrt(2) -> -3 dB lower, (b) 0.5*(rms_L+rms_R) -> -6 dB lower, (c) max(rms_L, rms_R) -> 0 dB!
# Also run symmetric (hi on BOTH L and R):
L_sym = array.array("f", [0.0] * (M * 2))
for i in range(M):
    lo = 0.5 * math.sin(2*math.pi*200.0*i/48000.0)
    hi = 0.015 * math.sin(2*math.pi*10000.0*i/48000.0)
    L_sym[2*i] = f32(lo + hi); L_sym[2*i+1] = f32(lo + hi)
ref_sym = oracle.run_box(box_hf, L_sym, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
u_sym, _ = find_exact_sf(L_sym, ref_sym, 45)
D_sym = 40.0 * math.log10(u2f(u_sym) / (1.0 + 1e-6)) - 30.0
print(f"  Symmetric (hi on L&R): D={D_sym:.6f} dB ({hex(u_sym)})")
print(f"  Asymmetric (hi on L only): D={D_ref:.6f} dB ({hex(u_ref)})  delta = {D_ref - D_sym:+.6f} dB (-3.01 => RMS sum, -6.02 => mean of RMS, 0 => max!)")

print("\n=== TEST B: Also check 200Hz(0.5) on L, 0.0 on R! ===")
L_m = array.array("f", [0.0] * (M * 2))
for i in range(M):
    lo = 0.5 * math.sin(2*math.pi*200.0*i/48000.0)
    hi = 0.015 * math.sin(2*math.pi*10000.0*i/48000.0)
    L_m[2*i] = f32(lo + hi); L_m[2*i+1] = 0.0
ref_m = oracle.run_box(box_hf, L_m, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
# check ch0 only
u_m, _ = find_exact_sf(L_m, ref_m, 45)
D_m = 40.0 * math.log10(u2f(u_m) / (1.0 + 1e-6)) - 30.0
print(f"  Mono (lo+hi on L, 0 on R): D={D_m:.6f} dB ({hex(u_m)})  delta_vs_sym = {D_m - D_sym:+.6f} dB")

print("\n=== TEST C: Check 7 kHz (du=-3 earlier!) with vDSP_biquadm(ord=1) ===")
# Run our step159 vDSP_biquadm(ord=1) on 7kHz 2-tone and check du!
from stages.stage09_cfrk import Stage09ControlFreak
M2 = 60 * 512
L7 = array.array("f", [0.0] * (M2 * 2))
for i in range(M2):
    v = f32(0.5 * math.sin(2*math.pi*200.0*i/48000.0) + 0.0128 * math.sin(2*math.pi*7000.0*i/48000.0))
    L7[2*i] = v; L7[2*i+1] = v
ref7 = oracle.run_box(box_hf, L7, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
u_ref7, _ = find_exact_sf(L7, ref7, 55)
print(f"  7 kHz oracle blk 55: {hex(u_ref7)}")
# Save L7 to scratch for C check
Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/test7k.f32").write_bytes(L7.tobytes())
