import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def main():
    Ni = 4096
    pk_idx = 2048 + 352
    ov_pk = [
        ("LSM", 1048580, 1.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1048590, 0.0),
    ]

    print("=== 1. PeakOnly impulse right around onset 0.98415107 ===")
    for amp in (0.9840, 0.9842, 0.985, 0.990, 0.995, 1.000, 1.020, 1.100, 1.500, 2.000, 4.000):
        xi = array.array("f", [0.0] * (Ni * 4)); xi[2048 * 4] = amp
        r = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
        out_pk = r[pk_idx * 4]
        # Extract g4 from lag=0: out_pk = amp * (19/320 + g4 * 301/320)
        g4 = (out_pk / amp - 19.0/320.0) / (301.0/320.0)
        print(f"  amp={amp:7.4f}: out[pk]={out_pk:.8f}, g4={g4:.8f}, (1-g4)*amp={(1-g4)*amp:.8f}")

    print("\n=== 2. Check PeakOnly impulse hold & release exact frame boundaries (t0=2048 vs t0=2144) ===")
    for t0 in (2048, 2100, 2143, 2144):
        x_nyq = array.array("f", [0.0] * (Ni * 4))
        x_imp = array.array("f", [0.0] * (Ni * 4))
        for i in range(Ni):
            x_nyq[i*4] = 0.001 * (1.0 if (i % 2 == 0) else -1.0)
        x_nyq[t0 * 4] += 2.0
        x_imp[t0 * 4] = 2.0
        r_pk = oracle.run_box("LSM", x_nyq, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
        r_imp = oracle.run_box("LSM", x_imp, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
        g4s = [(r_pk[i*4] - r_imp[i*4]) / (0.001 * (1.0 if ((i-352)%2==0) else -1.0)) for i in range(Ni)]
        # Find where g4 starts dropping (< 0.999999), where it hits bottom (~0.4552), and where it starts rising (> 0.4565 after peak)!
        t_drop = next(i for i in range(1500, Ni) if g4s[i] < 0.999999)
        g_bot = g4s[t_drop + 165]
        t_bot = next(i for i in range(t_drop, t_drop+200) if abs(g4s[i] - g_bot) < 1e-5)
        t_rise = next(i for i in range(t0+352+20, Ni) if g4s[i] > g_bot + 1e-3)
        print(f"  t0={t0} (pk={t0+352}): t_drop={t_drop}, t_bot={t_bot} (ramp={t_bot-t_drop}), t_rise={t_rise} (t_rise-t_bot={t_rise-t_bot}, t_rise-pk={t_rise-(t0+352)}), g_bot={g_bot:.7f}")
        # Print a few samples around t_rise!
        for k in range(t_rise - 4, t_rise + 5):
            print(f"    out={k} (k%256={k%256:3d}): g4={g4s[k]:.7f}")

    print("\n=== 3. VelOnly impulse right around onset 0.75898 -> check band gains! ===")
    ov_vel = [
        ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0),
        ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
        ("LSM", 1058838, 36.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0),
    ]
    for amp in (0.758, 0.760, 0.780, 0.850, 1.000, 1.500, 2.000):
        xi = array.array("f", [0.0] * (Ni * 4)); xi[2048 * 4] = amp
        rv = oracle.run_box("LSM", xi, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_vel)
        h_vi = [rv[(pk_idx + lag)*4] / amp for lag in range(-160, 161)]
        # DFT at k = 1, 3, 4, 6, 13 (band centers 0..4)
        gs = []
        for k in (1, 3, 4, 6, 13):
            s = h_vi[160] + sum((h_vi[160+lag] + h_vi[160-lag]) * math.cos(2*math.pi*k*lag/320.0) for lag in range(1, 160)) + 0.5*(h_vi[320]+h_vi[0])*math.cos(math.pi*k)
            gs.append(s)
        print(f"  Vel imp amp={amp:6.3f}: g=[{', '.join(f'{g:.5f}' for g in gs)}]")

if __name__ == "__main__":
    main()
