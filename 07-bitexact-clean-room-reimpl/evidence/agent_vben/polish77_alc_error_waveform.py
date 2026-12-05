import array
import math
import sys
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import Stage02VirtBass


def snr_db(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    err = np.sum((a - b) ** 2)
    return float("inf") if err == 0.0 else 10.0 * math.log10(np.sum(b ** 2) / err)


def main():
    sr = 48000.0
    N = 48000
    t = np.arange(N, dtype=np.float64) / sr

    for amp in [0.200, 0.202, 0.299, 0.300, 0.301]:
        x = [f32(amp * math.sin(2.0 * math.pi * 60.0 * ti)) for ti in t]
        inter = array.array("f", [0.0] * (2 * N))
        for i in range(N):
            inter[2 * i] = x[i]
            inter[2 * i + 1] = x[i]

        for bs in [512, 48, 1]:
            ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
                ("VirtBass", 1, 3.0),
            ]), 2)[0], dtype=np.float32)
            st = Stage02VirtBass(monitor=3)
            mod = np.array(oracle.deinterleave(st.process_interleaved(inter, block_size=bs), 2)[0], dtype=np.float32)
            e = mod.astype(np.float64) - ora.astype(np.float64)
            # Check first sample where |e| > 1e-6
            big = np.where(np.abs(e) > 1e-6)[0]
            first_big = int(big[0]) if len(big) > 0 else -1
            # FFT of e[16000:48000] to find dominant frequency of error!
            E = np.abs(np.fft.rfft(e[16000:48000]))
            freqs = np.fft.rfftfreq(32000, 1.0 / sr)
            top3 = np.argsort(E)[-3:][::-1]
            top_str = ", ".join(f"{freqs[i]:.1f}Hz({E[i]:.2e})" for i in top3)
            print(f"amp={amp:.3f} bs={bs:3d} | SNR={snr_db(mod, ora):6.2f} dB | max|e|={np.max(np.abs(e)):.3e} | first>1e-6={first_big:5d} | top3={top_str}")


if __name__ == "__main__":
    main()
