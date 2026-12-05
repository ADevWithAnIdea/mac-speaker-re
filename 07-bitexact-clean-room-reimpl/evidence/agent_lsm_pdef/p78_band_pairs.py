import sys, math
from array import array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

params = oracle.get_box_params("AID37_general", "LSM")
fs = 48000.0
ov_pk = [
    ("LSM", 1048583, 0.0), ("LSM", 1048581, 0.0),
    ("LSM", 1048582, 0.0), ("LSM", 1048580, 1.0),
    ("LSM", 1048584, 0.0), ("LSM", 1048590, 0.0),
    ("LSM", 1048587, 0.0),
]

# Pure band center frequencies (exact DFT bins for BC=[150, 450, 600, 900, 1950]):
# B0: 150 Hz (k=1), B1: 450 Hz (k=3), B2: 600 Hz (k=4), B3: 900 Hz (k=6), B4: 6000 Hz (k=40)
N = 4096
freqs = [(0, 150.0), (1, 450.0), (2, 600.0), (3, 900.0), (4, 6000.0)]

print("=== ALL 10 PURE BAND PAIRS (a1=0.9, a2=0.7, start=512, PeakOnly) ===")
for idx1 in range(5):
    for idx2 in range(idx1+1, 5):
        b1, f1 = freqs[idx1]
        b2, f2 = freqs[idx2]
        xt = array('f', [0.0]*(4*N))
        for i in range(512, N):
            env = min(1.0, (i - 512) / 500.0)
            xt[4*i] = env * (0.9 * math.sin(2*math.pi*f1*(i-512)/fs) + 0.7 * math.sin(2*math.pi*f2*(i-512)/fs))
        yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
        yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk).process_interleaved(xt, in_ch=4, block_size=256)[0::4]
        num = sum(r*r for r in yo)
        den = sum((r-p)*(r-p) for r,p in zip(yo, yp))
        snr = 10*math.log10(num/den) if den > 0 else 999
        ma = max(abs(r-p) for r,p in zip(yo, yp))
        print(f"  B{b1}({f1:4.0f})+B{b2}({f2:4.0f}): SNR={snr:6.2f} dB  max_abs={ma:.4e}")

# Also test SAME pair B1(450)+B3(900) with NON-harmonic frequencies B1(450)+B3(937) and B0(150)+B1(450)!
print("\n=== NON-HARMONIC vs HARMONIC check (start=512, PeakOnly) ===")
for f1, f2 in [(450.0, 900.0), (450.0, 937.0), (433.0, 900.0), (450.0, 6000.0), (450.0, 6013.0), (150.0, 300.0), (150.0, 900.0), (150.0, 913.0)]:
    xt = array('f', [0.0]*(4*N))
    for i in range(512, N):
        env = min(1.0, (i - 512) / 500.0)
        xt[4*i] = env * (0.9 * math.sin(2*math.pi*f1*(i-512)/fs) + 0.7 * math.sin(2*math.pi*f2*(i-512)/fs))
    yo = oracle.run_box("LSM", xt, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off", overrides=ov_pk)[0::4]
    yp = Stage10bLSMPdef.from_lsm_params(params, overrides=ov_pk).process_interleaved(xt, in_ch=4, block_size=256)[0::4]
    num = sum(r*r for r in yo)
    den = sum((r-p)*(r-p) for r,p in zip(yo, yp))
    snr = 10*math.log10(num/den) if den > 0 else 999
    ma = max(abs(r-p) for r,p in zip(yo, yp))
    print(f"  {f1:5.0f} + {f2:5.0f} Hz: SNR={snr:6.2f} dB  max_abs={ma:.4e}")
