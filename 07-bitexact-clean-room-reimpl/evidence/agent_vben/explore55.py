import array
import math
import sys
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle


def run_mon3(sig, alc, nld=1.0, fc=230.0, p3=4.0, p5=4.0, p6=4.0, bs=512):
    return oracle.deinterleave(oracle.run_box("VirtBass", sig, block_size=bs, overrides=[
        ("VirtBass", 1, 3.0), ("VirtBass", 0, float(alc)),
        ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3)),
        ("VirtBass", 5, float(p5)), ("VirtBass", 6, float(p6)),
        ("VirtBass", 9, float(nld)),
    ]), 2)[0]


def main():
    sr = 48000
    N = 4800

    # Test 1: Pure impulse at n=0, small enough that y_8k < 1e-4 everywhere!
    # max(|h_lp|) = 0.01 -> imp = 0.005 gives max |y_8k| = 5e-5 << 0.001
    s_imp = array.array("f", [0.0] * (N * 2))
    s_imp[0] = 0.005; s_imp[1] = 0.005
    for nld in (1.0, 3.0):
        m0 = np.array(run_mon3(s_imp, 0, nld=nld), dtype=np.float64)
        m1 = np.array(run_mon3(s_imp, 1, nld=nld), dtype=np.float64)
        c = oracle.compare_f32(array.array("f", m1), array.array("f", 0.4 * m0))
        print(f"Impulse 0.005 (NLD={nld}): m1 vs 0.4*m0 -> snr={c['snr_db']:.2f} dB, max_abs={c['max_abs']:.3e}")
        # Check ratio at samples where |m0| is large
        idx = np.where(np.abs(m0) > 0.1 * np.max(np.abs(m0)))[0]
        rats = m1[idx] / m0[idx]
        print(f"  ratio min={rats.min():.8f}, max={rats.max():.8f}, median={np.median(rats):.8f}")

    # Test 2: Frequency sweep of tiny sine (amp=1e-4, NLD=1) -> check m1/m0 amplitude & phase!
    print("\n=== Frequency sweep amp=1e-4, NLD=1 (m1 vs 0.4*m0) ===")
    for f in (30, 60, 100, 150, 200, 300):
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = 1e-4 * math.sin(2.0 * math.pi * f * i / sr)
            s[2 * i] = v; s[2 * i + 1] = v
        m0 = np.array(run_mon3(s, 0, nld=1.0), dtype=np.float64)
        m1 = np.array(run_mon3(s, 1, nld=1.0), dtype=np.float64)
        diff = m1 - 0.4 * m0
        snr = 10 * np.log10(np.sum((0.4 * m0)**2) / max(np.sum(diff**2), 1e-40))
        # Check ratio at start (first 0.05s) vs end (last 0.05s)
        r_start = np.sqrt(np.sum(m1[600:1800]**2) / np.sum(m0[600:1800]**2))
        r_end = np.sqrt(np.sum(m1[3600:4800]**2) / np.sum(m0[3600:4800]**2))
        print(f"  f={f:3d} Hz: snr={snr:6.2f} dB, rms_ratio(start)={r_start:.8f}, rms_ratio(end)={r_end:.8f}")

    # Test 3: LONG silence then tiny sine! Does 0.4 stay 0.4 after 2 seconds of silence?!
    N_long = 48000 * 2  # 2 seconds!
    s_sil = array.array("f", [0.0] * (N_long * 2))
    for i in range(N_long):
        v = 1e-4 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s_sil[2 * i] = v; s_sil[2 * i + 1] = v
    m0 = np.array(run_mon3(s_sil, 0, nld=1.0), dtype=np.float64)
    m1 = np.array(run_mon3(s_sil, 1, nld=1.0), dtype=np.float64)
    print("\n=== 2-second tiny sine (amp=1e-4, NLD=1): rms(m1)/rms(m0) vs time ===")
    for t_ms in (20, 50, 100, 200, 500, 750, 1000, 1500, 1900):
        i0 = int(t_ms * 48)
        r = np.sqrt(np.sum(m1[i0:i0+2400]**2) / np.sum(m0[i0:i0+2400]**2))
        print(f"  t={t_ms:4d} ms: rms_ratio = {r:.8f}")

    # Test 4: Inspect exact waveform of diff = m1 - 0.4*m0 on amp=1e-4 60 Hz!
    s = array.array("f", [0.0] * (N * 2))
    for i in range(N):
        v = 1e-4 * math.sin(2.0 * math.pi * 60.0 * i / sr)
        s[2 * i] = v; s[2 * i + 1] = v
    m0 = np.array(run_mon3(s, 0, nld=1.0), dtype=np.float64)
    m1 = np.array(run_mon3(s, 1, nld=1.0), dtype=np.float64)
    diff = m1 - 0.4 * m0
    # Compute FFT of m0 and diff (second half)
    M0 = np.abs(np.fft.rfft(m0[2400:]))
    DF = np.abs(np.fft.rfft(diff[2400:]))
    freqs = np.fft.rfftfreq(2400, 1.0 / sr)
    top = np.argsort(DF)[::-1][:8]
    print("\n=== Spectrum of (m1 - 0.4*m0) on amp=1e-4, 60 Hz, NLD=1 ===")
    for idx in top:
        print(f"  f={freqs[idx]:7.1f} Hz: |M0|={M0[idx]:.4e}, |Diff|={DF[idx]:.4e}, ratio={DF[idx]/max(M0[idx],1e-30):.6e}")


if __name__ == "__main__":
    main()
