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

def eval_block_nd(x_in, y_ref, b, bs, sf):
    inv_sf = f32(1.0 / sf)
    i0, i1 = b * 2 * bs, (b + 1) * 2 * bs
    nd = 0
    for i in range(i0, i1):
        u = f32(x_in[i] * sf)
        if u > 2.965: u = f32(2.965)
        elif u < -2.965: u = f32(-2.965)
        w = f32(f32(f32(-c3 * u) * u + c1) * u)
        if f32(w * inv_sf) != y_ref[i]: nd += 1
    return nd

def find_exact_sf(x_in, y_ref, b, bs):
    i0, i1 = b * 2 * bs, (b + 1) * 2 * bs
    best_i = max(range(i0, i1), key=lambda i: abs(x_in[i]))
    x, y = x_in[best_i], y_ref[best_i]
    val = (c1 - y / x) / (c3 * x * x)
    sf_est = math.sqrt(max(val, 0.01))
    u0 = f2u(sf_est)
    best_u, best_nd = u0, 9999
    for du in range(-100, 101):
        nd = eval_block_nd(x_in, y_ref, b, bs, u2f(u0 + du))
        if nd < best_nd:
            best_nd, best_u = nd, u0 + du
            if best_nd == 0: break
    return best_u, best_nd

print("=== Test 1: Pure ZERO on blocks 0..b-1, then 0.5 DC on block b (bs=128) ===")
# Wait: on block b, a step to 0.5 DC has HPF transient! Instead, put 0.5 DC on ALL blocks? No, step at 0!
# Instead: put 0.0 on blocks 0..b-1, and 0.5*sin(100Hz) on block b? Wait, 100Hz has tiny HPF transient.
# BEST: run TWO identical signals except block 0..9 = 0.0 (exact silence -> d_blk = floor!), and block 10..15 = 0.5*sin(20Hz) (or 0.5*cos? No, 0.5*sin starts at 0 with tiny slope 2*pi*20/48000 = 0.0026 -> 4th-order 7k HPF output is < 1e-12!)
for A in [0.5, 0.1, 0.05]:
    bs = 128
    n_blk = 17
    M = n_blk * bs
    L = array.array("f", [0.0] * (M * 2))
    # Pure silence on blocks 0..9, then 20 Hz sine starting smoothly at block 10!
    for i in range(10 * bs, M):
        t = (i - 10 * bs)
        # C2 smooth ramp over 64 samples? No, 20 Hz sine^3? Just sin(2*pi*20*t/48000) -> 0.5*sin^2? Just A*sin(2*pi*20*t/48000)
        v = f32(A * math.sin(2*math.pi*20.0*t/48000.0))
        L[2*i] = v; L[2*i+1] = v
    ref = oracle.run_box(box_hf, L, 2, block_size=bs, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
    pred = Stage09ControlFreak.from_introspect(box_hf, enable_limiter=0, os_mode=0, deesser_strength=0.0).process_interleaved(L, 2, bs)
    print(f"\n--- Silence blk 0..9, then 20 Hz A={A} on blk 10..16 (bs=128) ---")
    for b in range(10, 16):
        u_ref, nd_ref = find_exact_sf(L, ref, b, bs)
        u_prd, nd_prd = find_exact_sf(L, pred, b, bs)
        D_ref = 40.0 * math.log10(u2f(u_ref) / (1.0 + 1e-6)) - 30.0
        D_prd = 40.0 * math.log10(u2f(u_prd) / (1.0 + 1e-6)) - 30.0
        print(f"  blk {b:2d}: u_ref={hex(u_ref)}(nd={nd_ref}) u_prd={hex(u_prd)}(nd={nd_prd}) du={u_ref-u_prd:+5d} | D_ref={D_ref:.8f} D_prd={D_prd:.8f} diff={D_ref-D_prd:+.6e}")

print("\n=== Test 2: Pure 0.5*sin(100Hz) after 100 blocks of 0.5*sin(10kHz) (starting from D ~ 0 dB with ZERO turn-on transient!) ===")
# Wait: compare bs=64, 128, 256, 512 on exact same silence blocks 0..k-1 -> measure exact r(bs)!
for bs in [64, 128, 256, 512]:
    # Put silence for 1280 samples (20 blks of 64, 10 of 128, 5 of 256 -> wait, 3*512=1536 -> use 1536 samples silence!)
    n_sil = 1536 // bs
    n_tot = n_sil + 4
    M = n_tot * bs
    L = array.array("f", [0.0] * (M * 2))
    for i in range(1536, M):
        v = f32(0.5 * math.sin(2*math.pi*20.0*(i-1536)/48000.0))
        L[2*i] = v; L[2*i+1] = v
    ref = oracle.run_box(box_hf, L, 2, block_size=bs, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
    pred = Stage09ControlFreak.from_introspect(box_hf, enable_limiter=0, os_mode=0, deesser_strength=0.0).process_interleaved(L, 2, bs)
    b = n_sil  # block starting at sample 1536!
    u_ref, nd_ref = find_exact_sf(L, ref, b, bs)
    u_prd, nd_prd = find_exact_sf(L, pred, b, bs)
    D_ref = 40.0 * math.log10(u2f(u_ref) / (1.0 + 1e-6)) - 30.0
    D_prd = 40.0 * math.log10(u2f(u_prd) / (1.0 + 1e-6)) - 30.0
    # After (n_sil + 1) blocks of d_blk = -120 dB: D = -120 * (1 - r^(n_sil + 1))!
    r_ref = (1.0 + D_ref / 120.0) ** (1.0 / (n_sil + 1))
    tau_ref = -bs / (48000.0 * math.log(r_ref))
    print(f"  bs={bs:3d} (n_blks={n_sil+1:2d}): u_ref={hex(u_ref)} u_prd={hex(u_prd)} du={u_ref-u_prd:+6d} | D_ref={D_ref:.8f} D_prd={D_prd:.8f} | r_ref={r_ref:.10f} (exp={math.exp(-bs/4800):.10f}) tau={tau_ref:.8f}s")
