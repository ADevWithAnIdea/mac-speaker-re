import array, math, struct, sys
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage01_norm import Stage01Norm

SR = 48000
def f32_ulp(a, b):
    ia = struct.unpack("<i", struct.pack("<f", float(a)))[0]
    ib = struct.unpack("<i", struct.pack("<f", float(b)))[0]
    if ia < 0: ia = 0x80000000 - ia
    if ib < 0: ib = 0x80000000 - ib
    return ia - ib

# Sec 1: Branch 1 1 kHz 0 dBFS onset (bs=512 & bs=64): inspect EXACT per-block ULP!
for bs in [512, 64]:
    print(f"=== Branch 1 1 kHz 0 dBFS onset (bs={bs}) ===")
    N = 40 * 512
    x1 = array.array("f", [0.0]*(2*N))
    for i in range(N):
        v = math.sin(2.0*math.pi*1000.0*i/SR)
        x1[2*i] = v; x1[2*i+1] = v
    yo = oracle.run_box("Norm", x1, 2, block_size=bs)
    st = Stage01Norm(sample_rate=SR)
    ys = st.process_interleaved(x1, block_size=bs)
    max_u = 0; max_e = 0.0
    for i in range(2*N):
        e = abs(yo[i] - ys[i])
        if e > max_e: max_e = e
        if abs(yo[i]) > 1e-4:
            u = abs(f32_ulp(yo[i], ys[i]))
            if u > max_u: max_u = u
    print(f"  overall: max_abs={max_e:.3e}  max_ulp={max_u}")
    for b in range(0, 16):
        s0 = b*512; s1 = (b+1)*512
        mu = 0; me = 0.0; sd = 0.0
        for i in range(s0, s1):
            e = ys[2*i] - yo[2*i]
            if abs(e) > me: me = abs(e); sd = e
            if abs(yo[2*i]) > 0.1:
                u = abs(f32_ulp(yo[2*i], ys[2*i]))
                if u > mu: mu = u
        print(f"  b={b:2d}: max_abs={me:.3e} (signed={sd:+.3e})  max_ulp={mu:3d}")

# Sec 2: Check Branch 1 steady-state (b=25..39): is the error in vDSP_biquad, p_fast, log10f, or powf?
# Compare with 0 dBFS DC? No, HPF kills DC! Use 1 kHz 0 dBFS at b=30..39 where p_fast is in steady state!
print("\n=== Branch 1 steady-state (b=25..35, bs=512) ===")
for b in range(25, 36):
    i = b*512 + 400
    g_o = yo[2*i] / x1[2*(i-144)]
    g_s = ys[2*i] / x1[2*(i-144)]
    print(f"  b={b:2d}: g_o={g_o:.8f}  g_s={g_s:.8f}  ulp={f32_ulp(g_s, g_o):+4d}  dB_err={20*math.log10(g_s/g_o):+.7f}")
