import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
lf_in = oracle.interleave([chs_in[0], chs_in[1]])
hf_in = oracle.interleave([chs_in[2], chs_in[3]])

print("================ PART 1: Find exact sf_oracle on HF sat_only os=0 de=0 ================")
box_hf = "ControlFreakHF"
ref_hf = oracle.run_box(box_hf, hf_in, 2, block_size=512, overrides=[(box_hf, 14, 0), (box_hf, 1, 0), (box_hf, 19, 0)])
c1 = u2f(0x3f818043)
c3 = u2f(0x3e1d1a7f)

# Simulate our exact detector in Python to get our sf per block, and search ±8 ULP around it for 0/1024 diffs!
# Wait: we can also just read sf from ctypes or approximate it, or even simpler: run Stage09 with print? No, just compute detector in Python or brute-force around our model's sf!
# Let's quickly compute the exact 7k HPF + 13k LPF biquad in Python (float64) to get our sf per block
def butter4_hpf_13k_lpf_det(hf_L, hf_R, sr=48000.0, bs=512):
    # Exact bilinear Butterworth coefficients matching stage09_cfrk.c
    def butter2(fc, hp):
        K = math.tan(math.pi * fc / sr)
        q = 1.0 / math.sqrt(2.0)
        norm = 1.0 / (1.0 + K / q + K * K)
        if hp:
            b0 = norm; b1 = -2.0 * norm; b2 = norm
        else:
            b0 = K * K * norm; b1 = 2.0 * b0; b2 = b0
        a1 = 2.0 * (K * K - 1.0) * norm
        a2 = (1.0 - K / q + K * K) * norm
        return (b0, b1, b2, a1, a2)
    def butter4_hp(fc):
        K = math.tan(math.pi * fc / sr)
        secs = []
        for k in (1, 3):
            q = 1.0 / (2.0 * math.cos(math.pi * k / 8.0))
            norm = 1.0 / (1.0 + K / q + K * K)
            secs.append((norm, -2.0 * norm, norm, 2.0 * (K * K - 1.0) * norm, (1.0 - K / q + K * K) * norm))
        return secs
    secs = butter4_hp(7000.0) + [butter2(13000.0, False)]
    st = [[[0.0, 0.0] for _ in range(3)] for _ in range(2)]
    det_D = f32(0.0)
    max_sat_lin = 10.0 ** (6.0 / 20.0)
    out_info = []
    n_blk = len(hf_L) // bs
    for b in range(n_blk):
        i0, i1 = b * bs, (b + 1) * bs
        e_full = 0.0
        e_bp = 0.0
        pk = 0.0
        for c, ch in enumerate((hf_L, hf_R)):
            for i in range(i0, i1):
                x = float(ch[i])
                if abs(x) > pk: pk = abs(x)
                e_full += x * x
                y = x
                for s_idx, (b0, b1, b2, a1, a2) in enumerate(secs):
                    z1, z2 = st[c][s_idx]
                    o = b0 * y + z1
                    z1 = b1 * y - a1 * o + z2
                    z2 = b2 * y - a2 * o
                    st[c][s_idx][0] = z1; st[c][s_idx][1] = z2
                    y = o
                e_bp += y * y
        rms_full = f32(math.sqrt(f32(e_full) / f32(2 * bs)))
        rms_bp = f32(math.sqrt(f32(e_bp) / f32(2 * bs)))
        d_blk = f32(20.0 * math.log10(float(rms_bp) / (float(rms_full) + 1e-6) + 1e-6))
        r_blk = f32(math.exp(-bs / (0.1 * sr)))
        omr = f32(1.0 - r_blk)
        det_D = f32(omr * (d_blk - det_D) + det_D)
        s_db = f32(0.5 * (det_D + 30.0))
        if s_db > 0.0: s_db = 0.0
        if s_db < -5.0: s_db = -5.0
        S_det = 10.0 ** (float(s_db) / 20.0)
        blk_scale = (max_sat_lin / pk) if pk > max_sat_lin else 1.0
        sf = f32(S_det * float(f32(f32(blk_scale) + f32(1e-6))))
        out_info.append((b, det_D, d_blk, s_db, sf, rms_full, rms_bp, pk))
    return out_info

info_hf = butter4_hpf_13k_lpf_det(chs_in[2], chs_in[3])

def test_sf_block(b, sf_f):
    inv_sf = f32(1.0 / sf_f)
    i0, i1 = b * 1024, (b + 1) * 1024
    nd = 0
    for i in range(i0, i1):
        u = f32(hf_in[i] * sf_f)
        if u > 2.965: u = f32(2.965)
        elif u < -2.965: u = f32(-2.965)
        # vDSP_vpoly({-c3, 0, c1, 0}): (( (-c3)*u + 0 )*u + c1)*u + 0  (in f32)
        w = f32(f32(f32(f32(-c3 * u) * u) + c1) * u)
        y = f32(w * inv_sf)
        if y != ref_hf[i]:
            nd += 1
    return nd

for b in [186, 187, 188, 189, 200, 201, 202, 205, 209, 212]:
    _, det_D, d_blk, s_db, sf_m, rf, rb, pk = info_hf[b]
    u0 = f2u(sf_m)
    best_du, best_nd = 0, 9999
    for du in range(-10, 11):
        nd = test_sf_block(b, u2f(u0 + du))
        if nd < best_nd:
            best_nd, best_du = nd, du
    print(f"  blk {b:4d}: d_blk={d_blk:8.3f} det_D={det_D:8.4f} s_db={s_db:7.4f} | sf_m={hex(u0)} (nd={test_sf_block(b, sf_m):3d}) -> best du={best_du:+3d} ({hex(u0+best_du)}, nd={best_nd})")

print("\n================ PART 2: Exact TP=1 solo impulse g_inst (without w_hs distortion) ================")
box_lf = "ControlFreakLF"
T_eff_f = u2f(0x3f353bd4)  # 0.707944154739
# Wait: compare TP=1 solo impulse A directly against TP=0 solo impulse A_raw = A * h_try!
# At a fixed frame offset (e.g. off=256), BOTH pass through the EXACT same w_hs vDSP_conv!
# So if g_inst(TP=1, A) == g_inst(TP=0, A_raw), their outputs at off=250..270 will be 0 ULP IDENTICAL!
for A in [0.75, 0.85, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
    N = 4 * 512
    L = [0.0] * N
    L[2*512 + 200] = A
    for k in range(225, 245): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out_tp1 = oracle.run_box(box_lf, sig, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 1)])
    # Find the exact ULP of A_raw (in TP=0 at off=205) that matches out_tp1[2*(2*512+256)]!
    target_val = out_tp1[2*(2*512 + 256)]
    # Binary search A_raw in float32 ULPs around A * 1.0523042!
    u_lo = f2u(A * 1.0523030)
    u_hi = f2u(A * 1.0523055)
    # Since out decreases as A_raw increases:
    # Let's just find exact matching range [u_first, u_last] via coarse search then refine
    L0 = [0.0] * N
    for k in range(225, 245): L0[2*512 + k] = 0.5
    matches = []
    u_c = f2u(A * 1.0523042)
    for du in range(-6, 7):
        L0[2*512 + 205] = u2f(u_c + du)
        s0 = oracle.interleave([array.array("f", L0), array.array("f", L0)])
        o0 = oracle.run_box(box_lf, s0, 2, block_size=512, overrides=[(box_lf, 16, 0), (box_lf, 6, 0)])
        if o0[2*(2*512 + 256)] == target_val:
            matches.append(u_c + du)
    if matches:
        pk_lo, pk_hi = u2f(matches[0]), u2f(matches[-1])
        print(f"  A={A:5.2f}: pk_f32 in [{hex(matches[0])}..{hex(matches[-1])}] ({pk_lo:.9f}..{pk_hi:.9f}), pk/A in [{pk_lo/A:.10f}, {pk_hi/A:.10f}]")
    else:
        print(f"  A={A:5.2f}: NO MATCH near {hex(u_c)}! target={hex(f2u(target_val))}")
