import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

c1 = u2f(0x3f818043)
c3 = u2f(0x3e1d1a7f)
cl = u2f(0x403dc28f)
f_clip = cl * (c1 - c3 * cl * cl)
print(f"cl={cl:.9f} f_clip={f_clip:.9f}")

# X-RAY h_dn[0..48] DIRECTLY!
# Send a huge impulse A = 5.0 at n=100, with max_sat = 20 dB (so S = 1.0, blk_scale = 1.0)!
# Wait: at A = 5.0, z[200+k] = 2 * 5.0 * h_up[k] = 10.0 * h_up[k]:
#   k=24: 10 * 0.3750 = 3.750 > 2.965 (CLIPPED!)
#   k=23,25: 10 * 0.29165 = 2.9165 < 2.965 (NOT CLIPPED!)
# NOW! Send A = 4.6 and A = 4.601 (eps = 0.001):
#   Only k=24 is clipped (dz[224] == 0)!
#   Wait: even better! Send A = 4.0 (k=24 = 3.000 > 2.965, k=23 = 2.333 < 2.965)
#   AND compare with A = 4.0000001? No, use A = 4.2 and A = 4.6!
#   Wait: at A = 4.2, z[224] = 3.15 > 2.965 (CLIPPED!). At A = 4.6, z[224] = 3.45 > 2.965 (CLIPPED!).
#   Wait: z[223] changes nonlinearly because of cubic term!
#   EVEN CLEANER!! Put a tiny impulse at n=100 WITH A = 3.96? No:
#   HOW DO YOU MEASURE h_dn[k] DIRECTLY WITHOUT CUBIC CONTAMINATION?!
#   Send A1 = 4.0 and A2 = 4.0 + eps, AND compare against the exact cubic model!
#   OR EVEN SIMPLER: Send A = 0.5, 1.0, 2.0, 3.0, 4.0, 4.5, 6.0, 10.0, 100.0 with flav=1, max_sat=40 dB!
#   Wait: check what max_sat max value is! Probably 12 dB or 24 dB!
#   If max_sat = 12 dB (3.981), then for A <= 3.98, blk_scale = 1.0!
#   At A = 3.96: 2 * 3.96 * 0.375 = 2.970 > 2.965 (ONLY k=24 IS CLIPPED!!)!
#   Wait: at A = 3.96, 2 * 3.96 * 0.375 = 2.9700 > 2.96504 -> z[224] clips!
#   Let's check A = 3.90 (NOT clipped!) vs A = 3.97 (ONLY k=24 clipped!)!
#   Wait: at A = 3.90 vs A = 3.97, we can compare y(3.97) against y_cubic_unclipped(3.97)!!
#   THE DIFFERENCE y_oracle(3.97) - y_cubic_unclipped(3.97) IS PURELY:
#     (f_clip - f_cubic(2*3.97*h_up[24])) * h_dn[2m - 24]!!
#   WAIT A SECOND!! THAT GIVES h_dn[2m - 24] = h_dn[0, 2, 4, ..., 48] (ALL 25 EVEN TAPS OF h_dn!) DIRECTLY!!
#   AND WITH A = 5.5 (max_sat = 20 if allowed, else use a 2-sample signal [3.95, 3.95] so z[224] AND z[225] clip!),
#   WE GET ALL 24 ODD TAPS OF h_dn TOO!!

box = "ControlFreakHF"
# First check if max_sat=20 is accepted or clamped to 12 dB!
for ms in [12.0, 20.0]:
    x = array.array("f", [0.0]*(2*512)); x[2*100] = 5.0
    ov = [(box, 1, 0), (box, 14, 0), (box, 16, 1), (box, 10, 1), (box, 17, ms), (box, 19, 0.0)]
    y = oracle.run_box(box, x, 2, block_size=512, overrides=ov)
    print(f"os=0 max_sat={ms} A=5.0 -> y[100]={y[2*100]:.8f}")

# Now test os=1 with A = 3.95 vs 3.96 vs 3.97 vs 3.98 (all < 3.981 = 10^(12/20)!)
ov1 = [(box, 1, 1), (box, 14, 0), (box, 16, 1), (box, 10, 1), (box, 17, 12.0), (box, 19, 0.0)]
for A in [3.94, 3.95, 3.955, 3.96, 3.97, 3.98]:
    x = array.array("f", [0.0]*(2*512)); x[2*100] = A
    y = oracle.run_box(box, x, 2, block_size=512, overrides=ov1)
    # Check y[124] (center) and y[123], y[125]
    print(f"A={A:5.3f} (2*A*0.375={2*A*0.375:.5f}): y[123]={y[2*123]:+.9f} y[124]={y[2*124]:+.9f} y[125]={y[2*125]:+.9f} asym={y[2*123]-y[2*125]:+.2e}")
