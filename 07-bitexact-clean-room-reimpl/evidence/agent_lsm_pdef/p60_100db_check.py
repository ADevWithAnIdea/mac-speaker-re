import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from p58_test_new_peak_and_vel import H_band, vb0, vb2, va1, va2, vfs0, vlim0, waterfill

fs = 48000.0
ov_pk = [("LSM", 1048580, 1.0), ("LSM", 1048590, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]
ov_v0 = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]
ov_v_all = ov_v0 + [("LSM", 1058838, 40.0), ("LSM", 1058839, 0.0), ("LSM", 1058840, 0.0)]

def sim_fast(u_in, mode="peak", pre=160, atk_margin=0.99, vel_max_db=11.0, ign_lo=True, ign_hi=True, hv_on_u_raw=False, soft_knee=True):
    N = len(u_in)
    u_band = [[0.0]*N for _ in range(5)]
    nz = [i for i, v in enumerate(u_in) if v != 0.0]
    if len(nz) <= 10:
        for idx in nz:
            val = u_in[idx]
            for b in range(5):
                hb = H_band[b]
                for lag in range(-159, 160):
                    dst = idx + 160 - lag
                    if 0 <= dst < N:
                        u_band[b][dst] += val * hb[lag + 159]
    else:
        for b in range(5):
            hb = H_band[b]
            ub = u_band[b]
            for n in range(N):
                base = n - 319
                acc = 0.0
                for j in range(319):
                    k = base + j
                    if 0 <= k < N:
                        acc += u_in[k] * hb[j]
                ub[n] = acc
    u_del = [[0.0]*192 + u_band[b][:-192] for b in range(5)]
    eff_amp = 1.0 - 10.0**(-36.0/20.0)
    g_vel_min = 10.0**(-vel_max_db/20.0)
    alpha_fast = math.exp(-math.log(100.0) / (200.0 * 1e-3 * fs))
    alpha_low  = math.exp(-math.log(100.0) / (100.0 * 1e-3 * fs))
    ramp = [0.5 * (1.0 - math.cos(math.pi * (k + 1) / 160.0)) for k in range(160)]

    g_cur = [1.0]*5
    g_prev_wf = [1.0]*5
    y_out = [0.0]*N
    active = False

    for c0 in range(0, N, 256):
        c1 = min(c0 + 256, N)
        g_wf = [1.0]*5
        if mode == "peak":
            best_v = 0.0; best_n = c0
            for n in range(c0, c1):
                s = u_band[0][n]+u_band[1][n]+u_band[2][n]+u_band[3][n]+u_band[4][n]
                if abs(s) > best_v: best_v = abs(s); best_n = n
            if best_v > eff_amp:
                s = u_band[0][best_n]+u_band[1][best_n]+u_band[2][best_n]+u_band[3][best_n]+u_band[4][best_n]
                sgn = 1.0 if s >= 0 else -1.0
                g_wf = waterfill([sgn*u_band[b][best_n] for b in range(5)], [False]*5, eff_amp, 0.0)
                active = True
        elif mode == "vel":
            fixed = [ign_lo, False, False, False, ign_hi]
            v_chk = [[0.0]*(c1 - c0) for _ in range(5)]
            for b in range(5):
                z1 = z2 = 0.0
                ub = u_band[b]
                vc = v_chk[b]
                for k in range(pre + (c1 - c0)):
                    idx = c0 - pre + k
                    vv = ub[idx] * vfs0 if 0 <= idx < N else 0.0
                    y = vb0*vv + z1; z1 = -va1*y + z2; z2 = vb2*vv - va2*y
                    if k >= pre: vc[k - pre] = y
            best_v = 0.0; best_k = 0
            for k in range(c1 - c0):
                s = v_chk[0][k]+v_chk[1][k]+v_chk[2][k]+v_chk[3][k]+v_chk[4][k]
                if abs(s) > best_v: best_v = abs(s); best_k = k
            if best_v > 0.95 * vlim0:
                s = v_chk[0][best_k]+v_chk[1][best_k]+v_chk[2][best_k]+v_chk[3][best_k]+v_chk[4][best_k]
                sgn = 1.0 if s >= 0 else -1.0
                x = best_v / vlim0
                L = vlim0 * (1.0 - 0.05 * math.exp(-20.0 * (x - 0.95))) if soft_knee else vlim0
                g_wf = waterfill([sgn*v_chk[b][best_k] for b in range(5)], fixed, L, g_vel_min)
                active = True

        if not active:
            for i in range(c0, c1):
                y_out[i] = u_in[i - 352] if i >= 352 else 0.0
            continue

        g_floor = [min(g_wf[b], g_prev_wf[b]) for b in range(5)]
        g_atk_tgt = [None]*5
        g_atk_src = [0.0]*5
        for b in range(5):
            if g_wf[b] < g_cur[b]:
                g_atk_src[b] = g_cur[b]
                g_atk_tgt[b] = max(g_vel_min if mode == "vel" else 0.0, atk_margin * g_wf[b])

        for i in range(c0, c1):
            k = i - c0
            acc = 0.0
            for b in range(5):
                if g_atk_tgt[b] is not None:
                    if k < 160:
                        g_cur[b] = g_atk_src[b] + ramp[k] * (g_atk_tgt[b] - g_atk_src[b])
                    else:
                        g_cur[b] = g_atk_tgt[b]
                else:
                    al = alpha_low if b == 0 else alpha_fast
                    gf = g_floor[b]
                    if g_cur[b] < gf:
                        g_cur[b] = gf - al * (gf - g_cur[b])
                acc += g_cur[b] * u_del[b][i]
            y_out[i] = acc
        g_prev_wf = g_wf
    return array.array("f", y_out)

print("=== 1. PeakOnly impulse=2.0 ===")
ui2 = [0.0]*4096; ui2[2048] = 2.0
xi2 = array.array("f", [0.0]*(4096*4)); xi2[2048*4] = 2.0
ref_p1 = oracle.run_box("LSM", xi2, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
print(oracle.fmt_cmp("PeakOnly imp=2.0", oracle.compare_f32(array.array("f", ref_p1[::4]), sim_fast(ui2, "peak"))))

print("\n=== 2. PeakOnly 2-tone (450+900 Hz) ===")
N8 = 8192
u2 = [min(1.0, i/500.0)*(0.9*math.sin(2*math.pi*450*i/fs) + 0.7*math.sin(2*math.pi*900*i/fs)) for i in range(N8)]
xp2 = array.array("f", [0.0]*(N8*4))
for i in range(N8): xp2[i*4] = u2[i]
ref_p2 = oracle.run_box("LSM", xp2, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_pk)
print(oracle.fmt_cmp("PeakOnly 2-tone", oracle.compare_f32(array.array("f", ref_p2[::4]), sim_fast(u2, "peak"))))

print("\n=== 3. VelOnly impulse=1.0 ===")
ui1 = [0.0]*4096; ui1[2048] = 1.0
xi1 = array.array("f", [0.0]*(4096*4)); xi1[2048*4] = 1.0
ref_vi = oracle.run_box("LSM", xi1, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v_all)
print(oracle.fmt_cmp("VelOnly imp=1.0 (am=0.99)", oracle.compare_f32(array.array("f", ref_vi[::4]), sim_fast(ui1, "vel", atk_margin=0.99, vel_max_db=40.0, ign_lo=False, ign_hi=False))))
print(oracle.fmt_cmp("VelOnly imp=1.0 (am=1.00)", oracle.compare_f32(array.array("f", ref_vi[::4]), sim_fast(ui1, "vel", atk_margin=1.00, vel_max_db=40.0, ign_lo=False, ign_hi=False))))

print("\n=== 4. VelOnly 521+600 (CR=0), 150 Hz, 4000 Hz ===")
uv = [min(1.0, i/500.0)*(0.20*math.sin(2*math.pi*521*i/fs) + 0.10*math.sin(2*math.pi*600*i/fs)) for i in range(N8)]
xv = array.array("f", [0.0]*(N8*4))
for i in range(N8): xv[i*4] = uv[i]
ref_v2 = oracle.run_box("LSM", xv, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v0)
print(oracle.fmt_cmp("VelOnly 521+600 (CR=0)", oracle.compare_f32(array.array("f", ref_v2[::4]), sim_fast(uv, "vel", atk_margin=0.99, vel_max_db=11.0, ign_lo=True, ign_hi=True))))

for f_hz, amp in ((150.0, 0.35), (4000.0, 0.80)):
    uf = [min(1.0, i/1000.0)*amp*math.sin(2*math.pi*f_hz*i/fs) for i in range(N8)]
    xf = array.array("f", [0.0]*(N8*4))
    for i in range(N8): xf[i*4] = uf[i]
    rf = oracle.run_box("LSM", xf, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v_all)
    for pre in (159, 160, 161, 192):
        pr = sim_fast(uf, "vel", pre=pre, atk_margin=0.99, vel_max_db=40.0, ign_lo=False, ign_hi=False)
        print(oracle.fmt_cmp(f"VelOnly {f_hz:4.0f}Hz pre={pre}", oracle.compare_f32(array.array("f", rf[::4]), pr)))
