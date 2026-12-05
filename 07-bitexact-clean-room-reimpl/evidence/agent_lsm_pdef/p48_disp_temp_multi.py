import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

fs = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")

def run_test(label, x, overrides=None, block_size=512):
    ref = oracle.run_box("LSM", x, in_ch=4, mvsc=1.0, block_size=block_size,
                         protection="default", pilot="off", overrides=overrides)
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=overrides)
    pred = st.process_interleaved(x, in_ch=4, block_size=block_size)
    res = oracle.compare_f32(ref, pred)
    print(oracle.fmt_cmp(label, res))
    return ref, pred, res

print("=== 1. Isolated ControlDisplacement (DispOnly, 80 Hz @ 0.8 FS on ch0) ===")
N = 16384
xd = array.array("f", [0.0] * (N * 4))
for i in range(N):
    env = min(1.0, i / 1000.0)
    xd[i * 4 + 0] = 0.8 * env * math.sin(2.0 * math.pi * 80.0 * i / fs)
ov_disp = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 1.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0),
]
ref_d, pred_d, _ = run_test("DispOnly 80Hz@0.8 (CR=0)", xd, overrides=ov_disp)
# Also check steady-state gain in ref vs pred!
r_in = math.sqrt(sum(xd[i*4]**2 for i in range(8000, 14000)) / 6000)
r_or = math.sqrt(sum(ref_d[i*4]**2 for i in range(8000, 14000)) / 6000)
r_pr = math.sqrt(sum(pred_d[i*4]**2 for i in range(8000, 14000)) / 6000)
print(f"   steady gain: oracle={r_or/r_in:.5f} ({20*math.log10(r_or/r_in):+.2f} dB), pred={r_pr/r_in:.5f} ({20*math.log10(r_pr/r_in):+.2f} dB)")

print("\n=== 2. Isolated TempOnly on WOOFER (1 kHz @ 0.85 FS for 6s + 2s cooldown) ===")
Nt = int(8.0 * fs)
xtw = array.array("f", [0.0] * (Nt * 4))
for i in range(Nt):
    xtw[i * 4 + 0] = (0.85 if i < int(6.0 * fs) else 0.05) * math.sin(2.0 * math.pi * 1000.0 * i / fs)
    xtw[i * 4 + 2] = 0.01 * math.sin(2.0 * math.pi * 4000.0 * i / fs)
ov_tmp = [
    ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0),
    ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0),
]
ref_tw, pred_tw, _ = run_test("TempOnly woofer 1kHz@0.85 (8s)", xtw, overrides=ov_tmp)
for sec in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 5.9, 7.0, 7.8):
    i0 = int(sec * fs)
    ri = math.sqrt(sum(xtw[i*4]**2 for i in range(i0, i0+1024)) / 1024)
    ro = math.sqrt(sum(ref_tw[i*4]**2 for i in range(i0, i0+1024)) / 1024)
    rp = math.sqrt(sum(pred_tw[i*4]**2 for i in range(i0, i0+1024)) / 1024)
    print(f"   t={sec:4.1f}s: oracle={20*math.log10(ro/ri):+6.2f} dB, pred={20*math.log10(rp/ri):+6.2f} dB")

print("\n=== 3. Multi-limiter precedence: Temp + Vel simultaneously! ===")
# Drive ch0 with 521 Hz @ 0.40 (triggers Vel ~ -10.5 dB) AND ch2 with 4 kHz @ 0.25 (triggers Temp ~ -4 dB at t=2..3s!)
Nm = int(3.5 * fs)
xm = array.array("f", [0.0] * (Nm * 4))
for i in range(Nm):
    xm[i * 4 + 0] = 0.40 * math.sin(2.0 * math.pi * 521.0 * i / fs)
    xm[i * 4 + 2] = 0.25 * math.sin(2.0 * math.pi * 4000.0 * i / fs)
ov_v  = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 0.0), ("LSM", 1048587, 0.0)]
ov_t  = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 0.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0)]
ov_vt = [("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0), ("LSM", 1048582, 1.0), ("LSM", 1048583, 0.0), ("LSM", 1048584, 1.0), ("LSM", 1048587, 0.0)]
r_v  = oracle.run_box("LSM", xm, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_v)
r_t  = oracle.run_box("LSM", xm, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off", overrides=ov_t)
r_vt, p_vt, _ = run_test("Temp+Vel combined (3.5s)", xm, overrides=ov_vt)
for sec in (0.5, 1.5, 2.5, 3.3):
    i0 = int(sec * fs)
    ri = math.sqrt(sum(xm[i*4]**2 for i in range(i0, i0+2048)) / 2048)
    gv = 20*math.log10(math.sqrt(sum(r_v[i*4]**2 for i in range(i0, i0+2048)) / 2048) / ri)
    gt = 20*math.log10(math.sqrt(sum(r_t[i*4]**2 for i in range(i0, i0+2048)) / 2048) / ri)
    gvt = 20*math.log10(math.sqrt(sum(r_vt[i*4]**2 for i in range(i0, i0+2048)) / 2048) / ri)
    gp = 20*math.log10(math.sqrt(sum(p_vt[i*4]**2 for i in range(i0, i0+2048)) / 2048) / ri)
    print(f"   t={sec:3.1f}s: VelOnly={gv:+6.2f}, TempOnly={gt:+6.2f}, Oracle(V+T)={gvt:+6.2f}, Pred(V+T)={gp:+6.2f} (sum={gv+gt:+6.2f})")

print("\n=== 4. Combined Peak + Vel + Temp stress (100Hz@1.2 + 521Hz@0.3, default Pdef) ===")
xs = array.array("f", [0.0] * (16384 * 4))
for i in range(16384):
    xs[i*4 + 0] = 1.2 * math.sin(2.0 * math.pi * 100.0 * i / fs) + 0.3 * math.sin(2.0 * math.pi * 521.0 * i / fs)
    xs[i*4 + 1] = 0.8 * math.sin(2.0 * math.pi * 150.0 * i / fs) + 0.25 * math.sin(2.0 * math.pi * 600.0 * i / fs)
    xs[i*4 + 2] = 0.1 * math.sin(2.0 * math.pi * 4000.0 * i / fs)
    xs[i*4 + 3] = 0.1 * math.sin(2.0 * math.pi * 5000.0 * i / fs)
run_test("Stress Peak+Vel Pdef (bs=512)", xs, block_size=512)
# Verify bs=256 vs bs=512 invariance on BOTH oracle and Stage10b!
or256 = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=256, protection="default", pilot="off")
or512 = oracle.run_box("LSM", xs, in_ch=4, mvsc=1.0, block_size=512, protection="default", pilot="off")
pr256 = Stage10bLSMPdef.from_lsm_params(params).process_interleaved(xs, 4, 256)
pr512 = Stage10bLSMPdef.from_lsm_params(params).process_interleaved(xs, 4, 512)
print(oracle.fmt_cmp("Oracle bs=256 vs bs=512 invariance", oracle.compare_f32(or256, or512)))
print(oracle.fmt_cmp("Stage10b bs=256 vs bs=512 invariance", oracle.compare_f32(pr256, pr512)))
