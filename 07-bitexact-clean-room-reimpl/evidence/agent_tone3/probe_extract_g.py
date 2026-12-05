import sys, array, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

fs = 48000.0

# 1. Does the ~18.5 Hz LP2 smoother cutoff depend on f0?!
# Test step sine (-22 -> -16 dBFS) with p618=0 (noAR) at f0 = 200 Hz, 574.765 Hz, 2000 Hz!
print("=== 1. Check noAR step response vs f0 (200 Hz, 574.765 Hz, 2000 Hz) ===")
Ns = 24000
A1 = 10.0 ** (-22.0 / 20.0)
A2 = 10.0 ** (-16.0 / 20.0)
for f_test in [200.0, 574.765, 2000.0]:
    sig = array.array('f', [0.0]*(Ns*2))
    for i in range(Ns):
        A = A2 if (i >= 10240) else A1
        v = A * math.sin(2*math.pi*f_test*i/fs)
        sig[i*2] = v; sig[i*2+1] = v
    o = oracle.run_box('Tone1', sig, in_ch=2, block_size=512,
                       overrides=[('Tone1', 14, 1.0), ('Tone1', 27, f_test), ('Tone1', 618, 0.0)])
    def gw(t0, w=256):
        return 10*math.log10(sum(o[i*2]**2 for i in range(t0, t0+w)) / sum(sig[i*2]**2 for i in range(t0, t0+w)))
    glo = gw(8192, 1024); ghi = gw(20480, 1024)
    pts = [f"{dt*1000/fs:4.1f}ms:{(gw(10240+dt,256)-glo)/(ghi-glo):.3f}" for dt in [256, 512, 1024, 1536, 2048]]
    print(f"  f0={f_test:7.2f} Hz (lo={glo:+.2f}, hi={ghi:+.2f}): " + " | ".join(pts))

# 2. Extract EXACT sample-by-sample g_oracle(t) on a clean step sine (-22 -> -16 dBFS, AR 100/200, bs=512)
# by simulating BP(x) and taking (y - x) / BP(x) near peaks of BP(x)!
print("\n=== 2. Exact g_oracle(t) on AR 100/200 step (-22 -> -16 dBFS at t=10240 = blk 20, bs=512) ===")
f0 = 574.7650146484375; Q = 1.6
K = math.tan(math.pi * f0 / fs); d = 1 + K/Q + K*K
b0 = (K/Q)/d; b2 = -b0; a1 = 2*(K*K - 1)/d; a2 = (1 - K/Q + K*K)/d

sig = array.array('f', [0.0]*(Ns*2))
for i in range(Ns):
    A = A2 if (i >= 10240) else A1
    v = A * math.sin(2*math.pi*f0*i/fs)
    sig[i*2] = v; sig[i*2+1] = v
o_ar = oracle.run_box('Tone1', sig, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0)])
o_no = oracle.run_box('Tone1', sig, in_ch=2, block_size=512, overrides=[('Tone1', 14, 1.0), ('Tone1', 618, 0.0)])

# Run BP on sig
bp = [0.0]*Ns
z1 = z2 = 0.0
for i in range(Ns):
    x = sig[i*2]
    y = b0*x + z1
    z1 = -a1*y + z2
    z2 = b2*x - a2*y
    bp[i] = y

print("  Sample-by-sample g_lin = 1 + (y - x)/BP(x) around t=10240 (blk 20 start), printing peaks of |BP(x)|:")
for label, out_arr in [("AR 100/200", o_ar), ("noAR", o_no)]:
    print(f"  --- {label} ---")
    for t0 in range(10176, 11776, 64):
        best = max(range(t0, t0+64), key=lambda k: abs(bp[k]))
        gl = 1.0 + (out_arr[best*2] - sig[best*2]) / bp[best]
        gd = 20*math.log10(gl)
        print(f"    t={best:5d} (dt={best-10240:+5d}, blk={best//512}): gl={gl:.7f} ({gd:+.5f} dB)")
