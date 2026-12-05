import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")
st0 = Stage10bLSMPdef.from_lsm_params(params)
cc2 = st0.cfg_c.ch[2]
spkr2 = int(round(params[21504 + 2]["val"]))
T2 = 18432 + spkr2 * 1024
P2 = 1036 * 1024

# Exact steady-state electrical power of 4kHz unit sine through tweeter Y(z) (hi=7 + LR2)
yb = [cc2.therm_y_b[k] for k in range(5)]
ya = [cc2.therm_y_a[k] for k in range(5)]
def y_resp_real(f):
    z = complex(math.cos(2*math.pi*f/SR), math.sin(2*math.pi*f/SR))
    zm = [1.0, 1/z, 1/(z*z), 1/(z*z*z), 1/(z*z*z*z)]
    num = sum(yb[k]*zm[k] for k in range(5))
    den = sum(ya[k]*zm[k] for k in range(5))
    return (num / den).real

re_y4k = y_resp_real(4000.0)
vfs2 = cc2.volts_full_scale
p_unit_per_amp2 = 0.5 * (vfs2 ** 2) * re_y4k
print(f"Tw 4kHz: vfs={vfs2:.4f} Re(Y(4k))={re_y4k:.6f} S -> P_unit(amp=1)={p_unit_per_amp2:.4f} W")
print(f"  At amp=0.25: P_unit={p_unit_per_amp2*0.25**2:.5f} W -> steady dT_vc={p_unit_per_amp2*0.25**2*cc2.rth_vc:.2f} C (T_inf={50+p_unit_per_amp2*0.25**2*cc2.rth_vc:.2f} C)")
print(f"  P_eq(T_hard=135C) = {(135-50)/140:.5f} W -> g_eq(0.25)={math.sqrt(((135-50)/140)/(p_unit_per_amp2*0.25**2)):.5f}")
print(f"  P_eq(T_lim =140C) = {(140-50)/140:.5f} W -> g_eq(0.25)={math.sqrt(((140-50)/140)/(p_unit_per_amp2*0.25**2)):.5f}")
print(f"  P_eq(T_soft=120C) = {(120-50)/140:.5f} W -> g_eq(0.25)={math.sqrt(((120-50)/140)/(p_unit_per_amp2*0.25**2)):.5f}")

N_HEAT = 900 * 256; N_COOL = 300 * 256; N = N_HEAT + N_COOL
def trace_run(label, amp=0.25, extra=None):
    x2 = array.array("f", [0.0]*N)
    w = 2*math.pi*4000.0/SR
    for n in range(N_HEAT): x2[n] = amp * math.sin(w*n)
    for n in range(N_HEAT, N): x2[n] = 0.005 * math.sin(w*n)
    z = array.array("f", [0.0]*N)
    inp = oracle.interleave([z, z, x2, z])
    ovs = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 0.0), ("LSM", 1048584, 1.0), ("LSM", T2+5, 0.0)]
    if extra: ovs.extend(extra)
    yo = oracle.deinterleave(oracle.run_box("LSM", inp, in_ch=4, protection="default", block_size=256, overrides=ovs), 4)[2]
    # Simulate exact 1-node T_vc driven by Oracle's ACTUAL output power!
    dt = 256.0 / SR
    d_vc = math.exp(-dt / cc2.tau_vc)
    dt_vc = 0.0
    p_u = p_unit_per_amp2 * (amp ** 2)
    print(f"\n=== {label} ===")
    gs = []; ts = []
    for b in range(N // 256):
        s0 = b * 256
        a_ref = amp if b < (N_HEAT // 256) else 0.005
        ry = math.sqrt(sum(yo[i]*yo[i] for i in range(s0, s0+256)) / 256.0)
        g = ry / (a_ref / math.sqrt(2.0))
        p_act = (p_u if b < 900 else p_unit_per_amp2 * 0.005**2) * (g ** 2)
        dt_vc = dt_vc * d_vc + cc2.rth_vc * p_act * (1.0 - d_vc)
        t_vc = 50.0 + dt_vc
        gs.append(g); ts.append(t_vc)
    # Print key blocks: around soft onset, around 1st drop, between drops, around 2nd drop, cooldown!
    interesting = set(range(135, 145)) | set(range(198, 210)) | set(range(250, 560, 50)) | set(range(567, 578)) | {600, 700, 800, 890, 905, 920, 950, 1000, 1050, 1100, 1150, 1180}
    if amp != 0.25:
        # Also include blocks around drops
        for b in range(10, 890):
            if abs(gs[b] - gs[b-1]) > 0.015:
                interesting |= set(range(max(0, b-2), min(N//256, b+4)))
    for b in sorted(interesting):
        if b < len(gs):
            dg = gs[b] - gs[b-1] if b > 0 else 0.0
            print(f"  b={b:4d} (t={b*dt:5.3f}s): g={gs[b]:.5f} (dg={dg:+.5f})  T_vc={ts[b]:6.2f} C")

trace_run("BASE amp=0.25 (SlowRel=100s)", 0.25)
trace_run("amp=0.30 (SlowRel=100s)", 0.30)
trace_run("amp=0.40 (SlowRel=100s)", 0.40)
trace_run("BASE amp=0.25 (SlowRel=500s)", 0.25, [("LSM", 1048578, 500000.0)])
