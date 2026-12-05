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
        if f32(w * inv_sf) != y_ref[i]:
            nd += 1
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

# Use PURE DC=0.5 (or PURE SILENCE 0.0 on blocks 0..k-1, then DC=0.5 on block k)!
# Wait: on pure DC=0.5, after block 0 turn-on transient, 7k HPF output is 0.0!
# EVEN BETTER: put PURE ZERO (0.0) on blocks 0..b_probe-1 (so rms_full=0, rms_bp=0, d_blk=-120 dB EXACT!),
# and put 100 Hz (actually DC=0.5? No, DC=0.5 has a step transient on block b_probe -> use 0.0 on 0..b-1 and a smooth ramp?
# NO! On block b, det_D updates from block b's OWN d_blk! If we put 0.0 everywhere on blocks 0..b-1 and on block b we put 0.5*sin(2*pi*100*t) starting at 0,
# wait: even simpler, put 0.5*sin(2*pi*50*t) where 50 Hz has ZERO HPF leakage after block 0, AND measure blocks 11, 12, 13, 14 at bs=128!)
for bs in [128, 256, 512]:
    n_blk = 20 if bs == 128 else (10 if bs == 256 else 6)
    M = n_blk * bs
    L = array.array("f", [0.0] * (M * 2))
    # Smooth Hann fade-in over first 256 samples to eliminate step transient at sample 0!
    for i in range(M):
        env = 0.5 * (1.0 - math.cos(math.pi * i / 256.0)) if i < 256 else 1.0
        v = f32(0.5 * env * math.sin(2*math.pi*100.0*i/48000.0))
        L[2*i] = v; L[2*i+1] = v
    ref = oracle.run_box(box_hf, L, 2, block_size=bs, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
    pred = Stage09ControlFreak.from_introspect(box_hf, enable_limiter=0, os_mode=0, deesser_strength=0.0).process_interleaved(L, 2, bs)
    print(f"\n=== Smooth-start 100 Hz, bs={bs} ===")
    Ds = []
    for b in range(n_blk):
        if b * bs < 256: continue
        u_ref, nd_ref = find_exact_sf(L, ref, b, bs)
        u_prd, nd_prd = find_exact_sf(L, pred, b, bs)
        if u_ref != 0x3f800008 and u_ref != 0x3f0ff5a3:
            D_ref = 40.0 * math.log10(u2f(u_ref) / (1.0 + 1e-6)) - 30.0
            D_prd = 40.0 * math.log10(u2f(u_prd) / (1.0 + 1e-6)) - 30.0
            Ds.append((b, D_ref, D_prd, u_ref, u_prd))
            print(f"  blk {b:2d}: u_ref={hex(u_ref)}(nd={nd_ref}) u_prd={hex(u_prd)}(nd={nd_prd}) du={u_ref-u_prd:+5d} | D_ref={D_ref:.8f} D_prd={D_prd:.8f} diff={D_ref-D_prd:+.6e}")
    if len(Ds) >= 2:
        for i in range(len(Ds) - 1):
            b1, d1, _, _, _ = Ds[i]
            b2, d2, _, _, _ = Ds[i+1]
            r_obs = (d2 + 120.0) / (d1 + 120.0)
            r_exp = math.exp(-bs / 4800.0)
            print(f"    step {b1}->{b2}: r_obs={r_obs:.10f}  exp(-bs/4800)={r_exp:.10f}  tau_obs={-bs/(48000*math.log(r_obs)):.8f}s")
