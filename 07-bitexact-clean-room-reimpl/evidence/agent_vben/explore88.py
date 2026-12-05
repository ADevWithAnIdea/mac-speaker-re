import array
import math
import sys
from pathlib import Path
from scipy.signal import ellip

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import elliptic_lp_sos


def main():
    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    sos_py = elliptic_lp_sos(7, 1.0, 100.0, 2000.0, 48000.0)
    print("=== Compare pure-Python elliptic_lp_sos vs scipy.signal.ellip(7, 1, 100, 1/12) ===")
    for i in range(4):
        r = sos_sc[i]
        print(f"  scipy s{i}: b=[{r[0]:.15e}, {r[1]:.15e}, {r[2]:.15e}] a=[1, {r[4]:.15e}, {r[5]:.15e}]")
    for i, s in enumerate(sos_py):
        print(f"  py    s{i}: b=[{s[0]:.15e}, {s[1]:.15e}, {s[2]:.15e}] a=[1, {s[3]:.15e}, {s[4]:.15e}]")

    # Quick check of p13 (Input Gain), p14 (Output Gain), p15 (Bypass), Monitor=0!
    s = array.array("f", [0.1 * math.sin(2 * math.pi * 80 * (i // 2) / 48000) for i in range(2048 * 2)])
    o_m0 = oracle.run_box("VirtBass", s, block_size=512, overrides=[("VirtBass", 1, 0.0)])
    o_byp = oracle.run_box("VirtBass", s, block_size=512, overrides=[("VirtBass", 15, 1.0)])
    print("\nMonitor=0 vs input:", oracle.compare_f32(s, o_m0))
    print("Bypass=1  vs input:", oracle.compare_f32(s, o_byp))

    # Check p13 = -6 dB vs scaling input by 10^(-6/20)
    o_g0 = oracle.run_box("VirtBass", s, block_size=512, overrides=[("VirtBass", 13, 0.0), ("VirtBass", 14, 0.0)])
    o_in6 = oracle.run_box("VirtBass", s, block_size=512, overrides=[("VirtBass", 13, -6.0)])
    o_out6 = oracle.run_box("VirtBass", s, block_size=512, overrides=[("VirtBass", 14, -6.0)])
    g6 = 10.0 ** (-6.0 / 20.0)
    s_in6 = array.array("f", [v * g6 for v in s])
    o_ref_in6 = oracle.run_box("VirtBass", s_in6, block_size=512)
    print("p13=-6dB vs scaled input:", oracle.compare_f32(o_in6, o_ref_in6))
    print("p14=-6dB vs scaled output:", oracle.compare_f32(o_out6, array.array("f", [v * g6 for v in o_g0])))


if __name__ == "__main__":
    main()
