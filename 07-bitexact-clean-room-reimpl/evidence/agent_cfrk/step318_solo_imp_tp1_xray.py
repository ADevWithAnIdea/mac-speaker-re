import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]
def f32(x): return u2f(f2u(x))

box = "ControlFreakLF"
ov1 = [(box, 14, 1), (box, 16, 0), (box, 6, 1)]
T_eff = f32(10.0**(-3.0 / 20.0) * u2f(0x3f7fffd9))
print(f"T_eff = {T_eff:.10f} (0x{f2u(T_eff):08x})")

# Feed x[100] = A (peak at 100, delayed audio appears at 124!)
# Wait: at fr=124, audio is x[100]=A, and g_sm[124] is in the middle of the 74-sample hold plateau!
# Wait: hold starts when pk exceeds T_eff! For x[100]=A, p18 peak (k=5, m=6) appears at fr=106!
# Hold length is 74 (fr=106..179), half-sine is 24 (full plateau fr=129..179)!
# At fr=124, ONLY 18 samples of g_hold are at g_inst (the ramp!) — wait: to put audio x[100]=A ON THE PLATEAU,
# put a tiny probe x[120]=0.5 (delayed to fr=144, RIGHT IN THE MIDDLE OF THE FLAT PLATEAU fr=129..179!!)!
As = [0.85, 0.90, 1.00, 1.10, 1.25, 1.37, 1.50, 1.73, 2.00, 2.33, 2.75]
h5_candidates = [u2f(0x3f86b1e7 + d) for d in range(-2, 5)]

# Exact half-sine sum(w_hs) at bs=1:
sw = sum(math.sin(math.pi * (k + 1) / 25.0) for k in range(24))
inv_sw = f32(1.0 / sw)
whs = [f32(f32(math.sin(math.pi * (k + 1) / 25.0)) * inv_sw) for k in range(24)]

# Also measure exact sum(whs * g) in float32 via oracle TP=0!
for A in As:
    x = array.array("f", [0.0] * (2 * 256))
    x[2 * 100] = A
    x[2 * 120] = 0.5  # exact power of 2! Appears at fr=144 -> y[144] = 0.5 * g_sm[144]!
    y = oracle.run_box(box, x, 2, block_size=1, overrides=ov1)
    # y[144] = 0.5 * g_sm[144] -> g_sm[144] = 2.0 * y[144] EXACT!
    g_sm = 2.0 * y[2 * 144]
    # Check what g_inst gives g_sm when convolved with whs (at bs=1, g_sm == g_inst * sum(whs))
    # Even simpler: check TP=0 with x[100] = A * h5 to get exact reference!
    # Invert pk = T_eff / g_sm
    pk_est = T_eff / g_sm
    h_est = pk_est / A
    # Also test each h5_cand: compute gi = f32(T_eff / f32(A * h)), then check g_sm
    matches = []
    for hc in h5_candidates:
        pk = f32(A * hc)
        gi = f32(T_eff / pk)
        # Approximate plateau g_sm = gi (within 0..1 ULP of sum(whs))
        if abs(int(f2u(gi)) - int(f2u(g_sm))) <= 1:
            matches.append(f"0x{f2u(hc):08x}(du={int(f2u(gi))-int(f2u(g_sm)):+d})")
    print(f"A={A:5.2f}: g_sm=0x{f2u(g_sm):08x} ({g_sm:.9f}) | pk/A={h_est:.9f} (0x{f2u(h_est):08x}) | cands: {' '.join(matches)}")
