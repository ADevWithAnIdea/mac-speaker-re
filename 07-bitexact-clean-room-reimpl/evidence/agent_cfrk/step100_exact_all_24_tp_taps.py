"""Step 100: EXACT 0-ULP extraction of ALL 12 taps of TP_P18_K[0..11] using the exact
vDSP_conv(..., w_hs + 23, -1) inversion AND safe B so Phase 1/8 ALWAYS dominates (including k=6!),
then test on slice 187..190 (the ONLY 71 diffs left in FULL STOCK ControlFreakLF!!).
"""
import array
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import as_f32_ptr, f32

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
acc.vDSP_conv.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.POINTER(ctypes.c_float), ctypes.c_long, ctypes.c_size_t, ctypes.c_size_t]

T_eff = f32(pow(10.0, -3.0 / 20.0) * u2f(0x3f7fffd9))
sw = sum(math.sin(math.pi * (k + 1) / 25.0) for k in range(24))
inv_sw = f32(1.0 / sw)
w_hs = array.array("f", [f32(f32(math.sin(math.pi * (k + 1) / 25.0)) * inv_sw) for k in range(24)])
w_hs_end = ctypes.cast(ctypes.addressof(ctypes.c_float.from_buffer(w_hs)) + 23 * 4, ctypes.POINTER(ctypes.c_float))

def exact_g_set_from_oracle(sig_L):
    N = len(sig_L)
    inp = oracle.interleave([array.array("f", sig_L), array.array("f", [0.5] * N)])
    out = oracle.run_box("ControlFreakLF", inp, 2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)])
    gs = [f2u(f32(2.0 * out[f * 2 + 1])) for f in range(235, 267)]
    u0 = min(gs)
    buf_in = array.array("f", [0.0] * (512 + 23))
    buf_out = array.array("f", [0.0] * 512)
    hits = []
    for dg in range(-4, 5):
        gc = u2f(u0 + dg)
        for i in range(len(buf_in)): buf_in[i] = gc
        acc.vDSP_conv(as_f32_ptr(buf_in), 1, w_hs_end, -1, as_f32_ptr(buf_out), 1, 512, 24)
        if all(f2u(buf_out[f]) == gs[k] for k, f in enumerate(range(235, 267))):
            hits.append(u0 + dg)
    return hits

cur_p18 = [-0.008985052, 0.016120173, -0.028804940, 0.051531751, -0.110726977, 1.052304268,
            0.148649097, -0.064348511, 0.035940055, -0.021273397, 0.011891911, 0.001849819]
cur_p38 = [-0.020480744, 0.035808526, -0.063027567, 0.109933159, -0.216828023, 0.844061378,
            0.503425050, -0.180230121, 0.096458769, -0.056024095, 0.031711332, -0.031579370]

# Step 1: Re-verify TP_P18_K[5] with exact w_hs_end -1!
print("=== 1. VERIFY TP_P18_K[5] ===")
As = [1.0, 2.0, 4.0] + [f32(0.85 + j * 0.0913) for j in range(16)]
obs5 = [(A, set(exact_g_set_from_oracle([0.0]*200 + [A] + [0.0]*311))) for A in As]
for d in range(-2, 3):
    u = f2u(f32(cur_p18[5])) + d
    h = u2f(u)
    ok = sum(1 for A, gs in obs5 if f2u(f32(T_eff / f32(h * A))) in gs)
    print(f"  h=0x{u:08x} ({h:.10f}): ok={ok}/{len(obs5)}")

p18_5 = u2f(0x3f86b1e8)
new_p18 = list(cur_p18)
new_p18[5] = p18_5

print("\n=== 2. EXTRACT ALL 11 OTHER TAPS TP_P18_K[k] WITH EXACT p18_5 = 0x3f86b1e8 ===")
for k in range(12):
    if k == 5: continue
    # For k=6, use negative B (-0.4..-0.6)*A so Phase 1/8 (1.052 - 0.149*0.5 = 0.978) beats Phase 3/8 (0.844 - 0.503*0.5 = 0.592)!
    # Wait: if B = -0.5*A at 201, check Phase 7/8 at 205 (A*p18[5] + B*p18[4] = 1.052 + 0.111*0.5 = 1.108 > 0.978!!)!
    # WHOA!! GOOD CATCH!! For k=6 (x[201] = B), Phase 7/8 at 205 uses p18[4]*B (-0.111*B)!
    # If B > 0 (say B = +0.25*A):
    #   Phase 1/8 at 206: 1.0523 + 0.1486*0.25 = 1.0895
    #   Phase 7/8 at 205: 1.0523 - 0.1107*0.25 = 1.0246 (BEATEN!)
    #   Phase 3/8 at 206: 0.8441 + 0.5034*0.25 = 0.9699 (BEATEN!)
    #   Phase 5/8 at 205: 0.8441 - 0.2168*0.25 = 0.7899 (BEATEN!)
    # YES!! For k=6, B in [+0.20, +0.40]*A makes Phase 1/8 at 206 STRICTLY DOMINATE ALL OTHER 3 PHASES!!
    # Let's verify for EVERY k that our chosen (sgn, fracs) makes Phase 1/8 at 206 STRICTLY DOMINANT!
    if k == 6:
        sgn = 1.0; fracs = [0.22, 0.28, 0.34, 0.40]
    elif k == 4:
        # x[199] = B, x[200] = A. Choose B = -frac*A (since p18[4] = -0.1107 < 0, B*p18[4] > 0!).
        # Check Phase 7/8 at 205: A*p18[5] + B*p18[6] = 1.0523 - 0.1486*frac < 1.0523 < Phase 1/8 (1.0523 + 0.1107*frac)!
        # Check Phase 3/8 at 206: A*p38[5] + B*p38[4] = 0.8441 + 0.2168*frac < Phase 1/8 for frac <= 0.9!
        sgn = -1.0; fracs = [0.60, 0.70, 0.80, 0.88]
    else:
        sgn = 1.0 if cur_p18[k] >= 0 else -1.0
        fracs = [0.70, 0.80, 0.88, 0.94]

    obs_k = []
    for A in [1.0, 1.25, 1.5, 2.0]:
        for frac in fracs:
            B = f32(sgn * frac * A)
            sig = [0.0]*512; sig[200] = A; sig[200 + (k - 5)] = B
            gset = set(exact_g_set_from_oracle(sig))
            obs_k.append((A, B, gset))
    ests = []
    for A, B, gs in obs_k:
        pk = T_eff / u2f(min(gs))
        ests.append((pk - p18_5 * A) / B)
    h_est = sum(ests) / len(ests)
    u0 = f2u(f32(h_est))
    best_f = (-1, []); best_n = (-1, [])
    for d in range(-16, 17):
        h = u2f(u0 + d)
        sf = sum(1 for A, B, gs in obs_k if f2u(f32(T_eff / f32(p18_5*A + h*B))) in gs)
        sn = sum(1 for A, B, gs in obs_k if f2u(f32(T_eff / f32(f32(p18_5*A) + f32(h*B)))) in gs)
        if sf > best_f[0]: best_f = (sf, [u0 + d])
        elif sf == best_f[0]: best_f[1].append(u0 + d)
        if sn > best_n[0]: best_n = (sn, [u0 + d])
        elif sn == best_n[0]: best_n[1].append(u0 + d)
    cur_u = f2u(f32(cur_p18[k]))
    win_list = best_f[1] if best_f[0] >= best_n[0] else best_n[1]
    win_u = win_list[len(win_list)//2]
    new_p18[k] = u2f(win_u)
    print(f"  k={k:2d}: cur=0x{cur_u:08x} -> new=0x{win_u:08x} ({new_p18[k]:+.9f}) du={win_u-cur_u:+3d} | fma={best_f[0]:2d}/16 ({len(best_f[1])}) nofma={best_n[0]:2d}/16 ({len(best_n[1])})")

print(f"Sum(new_p18) = {sum(new_p18):.10f} (cur={sum(cur_p18):.10f})")

# Step 3: Test new_p18 on slice 187..190 across ALL convolution modes!
print("\n=== 3. TEST new_p18 ON SLICE 187..190 (THE 71 DIFFS!) ===")
lib99 = ctypes.CDLL("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_cfrk/step99_tp.dylib")
lib99.test_tp_lim.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t]

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs = oracle.deinterleave(tone3, 4)
lf_in = oracle.interleave([chs[0], chs[1]])
st_f = 187 * 512; en_f = 190 * 512
sub_in = lf_in[st_f*2:en_f*2]
ref = oracle.run_box("ControlFreakLF", sub_in, 2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)])

p18_arr = array.array("f", new_p18)
p38_arr = array.array("f", cur_p38)
for cm, cname in [(0,"vDSP_rev"), (1,"vDSP_fwd"), (2,"fma_0..11"), (3,"fma_11..0"), (4,"nofma_0..11"), (5,"f64_dot"), (6,"48tap_4x")]:
    out = array.array("f", [0.0]*len(sub_in))
    lib99.test_tp_lim(cm, as_f32_ptr(p18_arr), as_f32_ptr(p38_arr), as_f32_ptr(sub_in), as_f32_ptr(out), en_f - st_f, 512)
    c = oracle.compare_f32(ref, out)
    print(f"  new_p18  {cname:11s}: diffs={c['diffs']:3d}, max_ulp={c['max_ulp']}, SNR={c['snr_db']:.2f} dB")
