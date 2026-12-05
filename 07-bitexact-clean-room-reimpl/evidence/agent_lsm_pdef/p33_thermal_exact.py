import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    fs = 48000.0
    params = oracle.get_box_params("AID37_general", "LSM")
    def pval(pid): return float(params[pid].get("val", params[pid].get("cur")))
    print("Thermal params ch0 (hi=18): Rth_vc=", pval(18435), "tau_vc=", pval(18436), "Rth_mag=", pval(18437), "tau_mag=", pval(18438), "Tamb=", pval(18439))
    print("Thermal params ch2 (hi=19): Rth_vc=", pval(19459), "tau_vc=", pval(19460), "Rth_mag=", pval(19461), "tau_mag=", pval(19462), "Tamb=", pval(19463))

    ov_tmp = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0), # TempOnly, CompRes=0
    ]

    print("\n=== 1. Tweeter (ch2) 4 kHz @ 0.25 FS for 3.0s, then 0.01 FS for 3.0s (cooldown) + check ch0 linking! ===")
    # Also put tiny 0.01 1kHz probe on ch0 to measure ch0 gain simultaneously!
    N = int(6.0 * fs)
    x = array.array("f", [0.0] * (N * 4))
    for i in range(N):
        x[i*4 + 0] = 0.01 * math.sin(2*math.pi*1000*i/fs)
        amp2 = 0.25 if i < int(3.0 * fs) else 0.01
        x[i*4 + 2] = amp2 * math.sin(2*math.pi*4000*i/fs)
    r = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_tmp)

    # Measure gain every 480 samples (10 ms) on ch2 AND ch0!
    print("  t_sec     g_ch2(lin)   g_ch2(dB)    g_ch0(lin)   diff(ch2-ch0)")
    first_diff_t = None
    prev_g = 1.0
    for ms in range(0, 6000, 100):
        t0 = int(ms * 48)
        if t0 + 352 + 480 > N: break
        in2 = math.sqrt(sum(x[i*4+2]**2 for i in range(t0, t0+480)))
        ou2 = math.sqrt(sum(r[(i+352)*4+2]**2 for i in range(t0, t0+480)))
        in0 = math.sqrt(sum(x[i*4+0]**2 for i in range(t0, t0+480)))
        ou0 = math.sqrt(sum(r[(i+352)*4+0]**2 for i in range(t0, t0+480)))
        g2 = ou2 / in2; g0 = ou0 / in0
        if ms % 200 == 0 or abs(g2 - prev_g) > 0.005:
            print(f"  {ms/1000:5.2f}s    {g2:.7f}   {20*math.log10(g2):+8.4f}     {g0:.7f}    {g2-g0:+.2e}")
            prev_g = g2

    # Find EXACT first frame where ch2 differs from identity (delayed by 352)!
    r0 = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
    for i in range(N):
        if r[i*4 + 2] != r0[i*4 + 2]:
            print(f"\n  Exact thermal onset frame (output): {i} (t_out={i/fs:.6f}s, i%256={i%256}, i%512={i%512})")
            # Print gain over next 256 samples (step 16)
            for k in range(0, 256, 16):
                idx = i + k
                if abs(r0[idx*4+2]) > 1e-4:
                    print(f"    out={idx} (+{k:3d}): g={r[idx*4+2]/r0[idx*4+2]:.8f}")
            break

    print("\n=== 2. Check exact thermal soft-zone & hard-panic steps at 10ms resolution around onset ===")
    # Print every 10ms from 0.50s to 1.50s
    for ms in range(500, 1500, 20):
        t0 = int(ms * 48)
        in2 = math.sqrt(sum(x[i*4+2]**2 for i in range(t0, t0+480)))
        ou2 = math.sqrt(sum(r[(i+352)*4+2]**2 for i in range(t0, t0+480)))
        g2 = ou2 / in2
        if g2 < 0.99999:
            print(f"  t={ms/1000:5.2f}s: g={g2:.7f} ({20*math.log10(g2):+8.4f} dB)")

    print("\n=== 3. Woofer (ch0) 1 kHz @ 0.5 FS for 5.0s (TempOnly) ===")
    Nw = int(5.0 * fs)
    xw = array.array("f", [0.0] * (Nw * 4))
    for i in range(Nw):
        xw[i*4 + 0] = 0.5 * math.sin(2*math.pi*1000*i/fs)
    rw = oracle.run_box("LSM", xw, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_tmp)
    rw0 = oracle.run_box("LSM", xw, in_ch=4, mvsc=1.0, block_size=512, protection="off", pilot="off", overrides=[("LSM", 1048587, 0.0)])
    t_on_w = next(i for i in range(Nw) if rw[i*4] != rw0[i*4])
    print(f"  Woofer 1kHz@0.5 onset frame: {t_on_w} ({t_on_w/fs:.6f}s, %256={t_on_w%256}, %512={t_on_w%512})")
    for ms in range(2800, 5000, 100):
        t0 = int(ms * 48)
        if t0 + 352 + 480 > Nw: break
        in0 = math.sqrt(sum(xw[i*4]**2 for i in range(t0, t0+480)))
        ou0 = math.sqrt(sum(rw[(i+352)*4]**2 for i in range(t0, t0+480)))
        g0 = ou0 / in0
        print(f"  t={ms/1000:5.2f}s: g={g0:.7f} ({20*math.log10(g0):+8.4f} dB)")

if __name__ == "__main__":
    main()
