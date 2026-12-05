import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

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
        # Note: vDSP_vpoly({-c3, 0, c1, 0}) -> fmaf(fmaf(-c3, u, 0), u, c1) * u
        w = f32(f32(f32(-c3 * u) * u + c1) * u)
        if f32(w * inv_sf) != y_ref[i]:
            nd += 1
    return nd

def find_exact_sf(x_in, y_ref, b):
    # Estimate sf from cubic term: y/x = c1 - c3 * sf^2 * x^2 -> sf = sqrt((c1 - y/x) / (c3 * x^2))
    i0, i1 = b * 1024, (b + 1) * 1024
    best_i = max(range(i0, i1), key=lambda i: abs(x_in[i]))
    x, y = x_in[best_i], y_ref[best_i]
    val = (c1 - y / x) / (c3 * x * x)
    sf_est = math.sqrt(max(val, 0.01))
    u0 = f2u(sf_est)
    best_u, best_nd = u0, 9999
    for du in range(-40, 41):
        nd = eval_block_nd(x_in, y_ref, b, u2f(u0 + du))
        if nd < best_nd:
            best_nd, best_u = nd, u0 + du
            if best_nd == 0: break
    return best_u, best_nd

def butter_mag(f, sr=48000.0):
    def sec_mag(fc, q, hp):
        K = math.tan(math.pi * fc / sr)
        w = 2.0 * math.pi * f / sr
        z = complex(math.cos(w), math.sin(w))
        norm = 1.0 / (1.0 + K / q + K * K)
        if hp: b0, b1, b2 = norm, -2*norm, norm
        else:  b0, b1, b2 = K*K*norm, 2*K*K*norm, K*K*norm
        a1 = 2*(K*K - 1)*norm; a2 = (1 - K/q + K*K)*norm
        return abs((b0 + b1/z + b2/(z*z)) / (1 + a1/z + a2/(z*z)))
    return (sec_mag(7000, 1/(2*math.cos(math.pi/8)), True)
            * sec_mag(7000, 1/(2*math.cos(3*math.pi/8)), True)
            * sec_mag(13000, 1/math.sqrt(2), False))

print("=== 1. Measure exact sf_oracle vs sf_model across frequencies (steady-state blk 55) ===")
for f_hz in [1000, 3000, 5000, 7000, 10000, 13000, 16000, 20000]:
    mag = butter_mag(f_hz)
    a_hi = min(0.3, 0.0178 * 0.5 / max(mag, 1e-4))
    M = 60 * 512
    L = array.array("f", [0.0] * (M * 2))
    for i in range(M):
        v = f32(0.5 * math.sin(2*math.pi*200.0*i/48000.0) + a_hi * math.sin(2*math.pi*f_hz*i/48000.0))
        L[2*i] = v; L[2*i+1] = v
    ref = oracle.run_box(box_hf, L, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
    pred = Stage09ControlFreak.from_introspect(box_hf, enable_limiter=0, os_mode=0, deesser_strength=0.0).process_interleaved(L, 2, 512)
    u_ref, nd_ref = find_exact_sf(L, ref, 55)
    u_prd, nd_prd = find_exact_sf(L, pred, 55)
    D_ref = 40.0 * math.log10(u2f(u_ref) / (1.0 + 1e-6)) - 30.0
    D_prd = 40.0 * math.log10(u2f(u_prd) / (1.0 + 1e-6)) - 30.0
    print(f"  f={f_hz:5d} Hz: u_ref={hex(u_ref)}(nd={nd_ref:2d}) u_prd={hex(u_prd)}(nd={nd_prd:2d}) du={u_ref-u_prd:+3d} | D_ref-D_prd={D_ref-D_prd:+.4e} dB")

print("\n=== 2. Check transient decay of det_D on PURE 100 Hz (ZERO bandpass filter involvement!) ===")
M = 12 * 512
L = array.array("f", [0.0] * (M * 2))
for i in range(M):
    v = f32(0.5 * math.sin(2*math.pi*100.0*i/48000.0))
    L[2*i] = v; L[2*i+1] = v
ref = oracle.run_box(box_hf, L, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
pred = Stage09ControlFreak.from_introspect(box_hf, enable_limiter=0, os_mode=0, deesser_strength=0.0).process_interleaved(L, 2, 512)
for b in range(6):
    u_ref, nd_ref = find_exact_sf(L, ref, b)
    u_prd, nd_prd = find_exact_sf(L, pred, b)
    print(f"  100Hz blk {b:2d}: u_ref={hex(u_ref)}(nd={nd_ref:2d}) u_prd={hex(u_prd)}(nd={nd_prd:2d}) du={u_ref-u_prd:+3d}")

# ALSO test pure 100 Hz at bs=128 so det_D crosses [-30, -40] across MULTIPLE blocks (blocks 10..15)!
print("\n=== 3. Pure 100 Hz at bs=128 (multiple unclamped blocks, ZERO filter involvement!) ===")
ref128 = oracle.run_box(box_hf, L, 2, block_size=128, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
pred128 = Stage09ControlFreak.from_introspect(box_hf, enable_limiter=0, os_mode=0, deesser_strength=0.0).process_interleaved(L, 2, 128)
print("  " + oracle.fmt_cmp("100Hz bs=128 full", oracle.compare_f32(ref128, pred128)))
for b in range(8, 17):
    i0, i1 = b * 256, (b + 1) * 256
    nd = sum(1 for i in range(i0, i1) if ref128[i] != pred128[i])
    print(f"    bs=128 blk {b:2d}: nd={nd}/256")
