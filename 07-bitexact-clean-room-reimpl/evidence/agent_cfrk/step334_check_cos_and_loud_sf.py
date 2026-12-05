import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]
def f32(x): return u2f(f2u(x))

# Check loud blk_pk > max_sat_lin (blk_pk = 2.0, max_sat_db = +1.0 dB) in ControlFreakLF sat_only!
box = "ControlFreakLF"
ov = [(box, 14, 0), (box, 16, 1), (box, 10, 1)]
# 2 blocks: block 0 puts D into (-40, -30) or -5 dB; block 1 has blk_pk = 2.0!
x = array.array("f", [0.0] * (2 * 512))
for i in range(512):
    x[2*i] = 2.0 * math.sin(2*math.pi*400.0*i/48000.0)
    x[2*i+1] = 1.5 * math.cos(2*math.pi*400.0*i/48000.0)
ref = oracle.run_box(box, x, 2, block_size=512, overrides=ov)

# Compare candidate sf formulas when blk_pk > max_sat_lin:
blk_pk = max(abs(v) for v in x)
max_sat_lin = f32(10.0**(1.0 / 20.0))
# Block 0 starts at D=0 -> d_blk ~ -120 -> D ~ -12.14 > -30 -> s_db = 0.0!
# Wait: make it 5 blocks so D drops into (-40, -30) and s_db is non-zero (e.g. -3 dB) AND blk_pk = 2.0!
x5 = array.array("f", [0.0] * (2 * 5 * 512))
for b in range(4):
    for i in range(512):
        # low-freq only -> d=-120 -> after 4 blocks D = -120*(1 - 0.8988^4) = -41.7 -> wait 3 blocks: -32.8 -> s_db = -1.4 dB!
        x5[2*(b*512+i)] = 0.1 * math.sin(2*math.pi*400.0*i/48000.0)
for i in range(512):
    x5[2*(3*512+i)] = 2.0 * math.sin(2*math.pi*400.0*i/48000.0)
ref5 = oracle.run_box(box, x5, 2, block_size=512, overrides=ov)
# Extract exact sf on block 3 (frames 1536..2047) where s_db != 0 AND blk_pk = 2.0 > max_sat_lin!
# At block 3, check ref5 vs our formula:
# In block 3, blk_pk = 2.0, s_db ~ -1.8 dB!
blk3_in = [x5[2*(3*512+i)] for i in range(512)]
blk3_ref = [ref5[2*(3*512+i)] for i in range(512)]
# Invert sf from y = (c1*u - c3*u^3)/sf = c1*x - c3*sf^2*x^3 => sf = sqrt((c1*x - y)/(c3*x^3))!
c1 = u2f(0x3f818043); c3 = u2f(0x3e1d1a7f)
# Pick largest x where u = x*sf < 2.965
sfs = []
for xv, yv in zip(blk3_in, blk3_ref):
    if abs(xv) > 1.5:
        sf_est = math.sqrt((c1 * xv - yv) / (c3 * xv**3))
        sfs.append(sf_est)
sf_avg = sum(sfs) / len(sfs)
# Exact 0-ULP search around sf_avg
u0 = f2u(sf_avg)
for du in range(-5, 6):
    sf = u2f(u0 + du); isf = f32(1.0 / sf)
    errs = 0
    for xv, yv in zip(blk3_in, blk3_ref):
        u = f32(xv * sf)
        # vDSP_vpoly order: fma(-c3, u^2, c1) * u
        y = f32(f32(f32(f32(-c3 * u) * u + c1) * u) * isf)
        if f2u(y) != f2u(yv): errs += 1
    if errs <= 2:
        print(f"Loud blk3 exact sf = {sf:.10f} (0x{f2u(sf):08x}), errs={errs}")
