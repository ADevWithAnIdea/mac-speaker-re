import sys, array, math, ctypes
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0; f0 = 574.7650146484375; Q = 1.6

# 1. Measure Tone1 noAR (p618=0) response to a SHORT BURST (128 samples = 2.67ms of -6 dBFS sine at f0, t=4096..4224)
# riding on top of a continuous -22 dBFS sine at f0 (so we're strictly in linear region AND can read g(t) directly from (y-x)/BP(x)!)
Ns = 12288
A_base = 10.0 ** (-22.0 / 20.0)
A_burst = 10.0 ** (-8.0 / 20.0)
sig = array.array('f', [0.0]*(Ns*2))
for i in range(Ns):
    A = A_burst if (4096 <= i < 4224) else A_base
    v = A * math.sin(2*math.pi*f0*i/fs)
    sig[i*2] = v; sig[i*2+1] = v

o_noar = oracle.run_box('Tone1', sig, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])
# Compute BP(sig)
K = math.tan(math.pi * f0 / fs); d = 1 + K/Q + K*K
b0 = (K/Q)/d; b2 = -b0; a1 = 2*(K*K - 1)/d; a2 = (1 - K/Q + K*K)/d
bp = [0.0]*Ns; z1 = z2 = 0.0
for i in range(Ns):
    x = sig[i*2]; y = b0*x + z1; z1 = -a1*y + z2; z2 = b2*x - a2*y; bp[i] = y

print("=== 1. Tone1 noAR response to 128-sample burst (-8 dBFS at t=4096..4224) on -22 dBFS carrier ===")
for t0 in range(4032, 6656, 64):
    best = max(range(t0, t0+64), key=lambda k: abs(bp[k]))
    gl = 1.0 + (o_noar[best*2] - sig[best*2]) / bp[best]
    gd = 20*math.log10(gl)
    print(f"  t={best:5d} (dt={best-4096:+5d}, {(best-4096)*1000/fs:+6.2f}ms): g={gd:+.4f} dB")

# 2. Check Tone2 Solo Slot 8 (type=17, noAR!) on system_sounds v050 and v075 + check its sidechain & filter!
cap = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff'
x2 = oracle.read_f32(f'{cap}/04_XTC.f32')
other_off = [('Tone2', 14 + s*10, 1.0) for s in range(25) if s != 8]
sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
lib_d = ctypes.CDLL(f'{sc}/libdyn_gen.dylib')
lib_d.run_dyn17_noar.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]
nf = len(x2) // 2
print("\n=== 2. Tone2 Solo Slot 8 (type=17, noAR!) on system_sounds v050 & v075 ===")
for v, g_v, f0_v in [(0.50, 7.5338, 372.671), (0.75, 5.5169, 366.281)]:
    y_s8 = oracle.run_box('Tone2', x2, in_ch=2, block_size=512, mvsc=v, overrides=other_off)
    for sco in [1, 2]:
        for tau in [0.3, 1.0, 3.0, 10.0]:
            L = array.array('f', x2[0::2]); R = array.array('f', x2[1::2])
            pL = (ctypes.c_float * nf).from_buffer(L); pR = (ctypes.c_float * nf).from_buffer(R)
            lib_d.run_dyn17_noar(pL, pR, nf, 512, 48000.0, f0_v, g_v, 2.5, -14.6952, 4, tau, 18.5, 4.0, 2.0, 0.1178, sco)
            pred = array.array('f', [0.0]*len(x2)); pred[0::2] = L; pred[1::2] = R
            cmp = oracle.compare_f32(y_s8[4096*2:], pred[4096*2:])
            print(f"  v={v:.2f} sco={sco} tau={tau:4.1f}ms: SNR={cmp['snr_db']:6.2f} dB max_abs={cmp['max_abs']:.4f}")
