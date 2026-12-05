import sys, math, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10b_lsm_pdef import Stage10bLSMPdef

SR = 48000.0
params = oracle.get_box_params("AID37_general", "LSM")

def check_thermal(label, ch_idx, freq, amp, t_heat, t_cool):
    N_h = int(t_heat * SR) // 256 * 256
    N_c = int(t_cool * SR) // 256 * 256
    N = N_h + N_c
    x = array.array("f", [0.0] * (N * 4))
    w = 2.0 * math.pi * freq / SR
    for n in range(N_h):
        x[n * 4 + ch_idx] = amp * math.sin(w * n)
    for n in range(N_h, N):
        x[n * 4 + ch_idx] = 0.005 * math.sin(w * n)
    ovs = [("LSM", 1048587, 0.0), ("LSM", 1048580, 0.0), ("LSM", 1048581, 0.0),
           ("LSM", 1048582, 0.0), ("LSM", 1048584, 1.0)]
    yo = oracle.deinterleave(oracle.run_box("LSM", x, in_ch=4, protection="default", block_size=512, overrides=ovs), 4)[ch_idx]
    st = Stage10bLSMPdef.from_lsm_params(params, overrides=ovs)
    yp = oracle.deinterleave(st.process_interleaved(x, 4, 512), 4)[ch_idx]
    res = oracle.compare_f32(yo, yp)
    print(f"\n=== {label}: SNR={res['snr_db']:.2f} dB, max_abs={res['max_abs']:.4f} ===")
    n_blks = N // 256
    step = max(1, n_blks // 28)
    for b in range(0, n_blks, step):
        s0 = b * 256
        a = amp if s0 < N_h else 0.005
        ro = math.sqrt(sum(yo[i]*yo[i] for i in range(s0, s0+256))/256.0) / (a / math.sqrt(2.0))
        rp = math.sqrt(sum(yp[i]*yp[i] for i in range(s0, s0+256))/256.0) / (a / math.sqrt(2.0))
        print(f"  b={b:4d} (t={b*256/SR:4.2f}s): g_O={ro:.5f}  g_P={rp:.5f}  diff={rp-ro:+.5f}")

check_thermal("TempOnly Tweeter 4kHz@0.25 (3s+3s)", 2, 4000.0, 0.25, 3.0, 3.0)
check_thermal("TempOnly Woofer 1kHz@0.85 (6s+2s)", 0, 1000.0, 0.85, 6.0, 2.0)
