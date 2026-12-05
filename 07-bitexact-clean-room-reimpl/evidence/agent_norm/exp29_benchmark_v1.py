import sys, math, struct, array, ctypes
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SR = 48000

# Load 3-tier TDF-II biquad from libstage10a for exact 200 Hz smoother (and sidechain filters!)
lib10 = ctypes.CDLL("/Users/user/gravity/audio_investigation/bitexact_reimpl/stages/libstage10a.dylib")
class LsmBiquad(ctypes.Structure):
    _fields_ = [
        ("b0", ctypes.c_float), ("b1", ctypes.c_float), ("b2", ctypes.c_float),
        ("a1", ctypes.c_float), ("a2", ctypes.c_float),
        ("H", ctypes.c_float * 8), ("C1", ctypes.c_float * 8), ("C2", ctypes.c_float * 8),
        ("z1", ctypes.c_float), ("z2", ctypes.c_float),
    ]
lib10.lsm_biquad_init.argtypes = [ctypes.POINTER(LsmBiquad)] + [ctypes.c_float]*5
lib10.lsm_biquad_process_block.argtypes = [ctypes.POINTER(LsmBiquad), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0/3.0) - a*a + 0.5*a*a*a
    elif a < 2.0: t = 2.0 - a; return t*t*t / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_bspline_curve(L, h=5.5, T=-12.0, M=8.0, U=9.0, D=10.0):
    k0 = math.floor((L - T) / h)
    return sum(pwl_gain(T + k * h, T, M, U, D) * bspline3((L - (T + k * h)) / h) for k in range(k0 - 1, k0 + 3))

# Exact BS.1770 stage 1 + Butter2 80 Hz HPF
B1_BS = [1.53512485958697, -2.69169618940638, 1.19839281085285]
A1_BS = [1.0, -1.69065929318241, 0.73248077421585]
k80 = math.tan(math.pi * 80.0 / SR)
n80 = 1.0 / (1.0 + math.sqrt(2.0)*k80 + k80*k80)
B_HP80 = [n80, -2.0*n80, n80]
A_HP80 = [1.0, 2.0*(k80*k80 - 1.0)*n80, (1.0 - math.sqrt(2.0)*k80 + k80*k80)*n80]

class NormProtoV1:
    def __init__(self, target=-12.0, max_gain=8.0, up_range=9.0, dn_range=10.0, exp_reset=-18.0):
        self.T = target
        self.M = max_gain
        self.U = up_range
        self.D = dn_range
        self.exp_reset = exp_reset
        self.delay_len = 144
        self.reset()

    def reset(self):
        # Audio delay line
        self.dL = [0.0] * self.delay_len
        self.dR = [0.0] * self.delay_len
        self.dpos = 0

        # Sidechain filters (3-tier TDF-II)
        self.sc1L = LsmBiquad(); self.sc1R = LsmBiquad()
        self.sc2L = LsmBiquad(); self.sc2R = LsmBiquad()
        for bq in (self.sc1L, self.sc1R):
            lib10.lsm_biquad_init(ctypes.byref(bq), *[mp.f32(v) for v in (B1_BS[0], B1_BS[1], B1_BS[2], A1_BS[1], A1_BS[2])])
        for bq in (self.sc2L, self.sc2R):
            lib10.lsm_biquad_init(ctypes.byref(bq), *[mp.f32(v) for v in (B_HP80[0], B_HP80[1], B_HP80[2], A_HP80[1], A_HP80[2])])

        # 200 Hz gain smoother (3-tier TDF-II)
        k200 = math.tan(math.pi * 200.0 / SR)
        self.b0_200 = mp.f32(k200 / (1.0 + k200))
        self.a1_200 = mp.f32((k200 - 1.0) / (1.0 + k200))
        self.g_bq = LsmBiquad()
        lib10.lsm_biquad_init(ctypes.byref(self.g_bq), self.b0_200, self.b0_200, 0.0, self.a1_200, 0.0)
        g_init = mp.f32(10.0 ** (eval_bspline_curve(self.exp_reset, 5.5, self.T, self.M, self.U, self.D) / 20.0))
        self.g_bq.z1 = mp.f32(g_init * (1.0 - self.b0_200))
        self.g_bq.z2 = 0.0

        # Internal 64-sample framing accumulator
        self.acc64_sum = 0.0
        self.acc64_cnt = 0
        self.sub_idx = 0 # count of completed 64-sample frames

        # Branch 1 (64-sample hop, tau=30ms attack, 50ms hold, adaptive release)
        self.alpha64 = math.exp(-64.0 / (SR * 0.030))
        self.p_fast = 0.0
        self.L_det1 = self.exp_reset
        self.det1_hold = 0
        self.det1_tau = 40.0 # adaptive release time constant

        # Branch 2 (512-sample hop, 1.0s median of 512-sample powers -> 30ms LPF, -3dB offset)
        self.acc512_sum = 0.0
        self.acc512_cnt = 0
        self.med_win = [0.0] * 98 # 98 * 512 = 50176 samples (half = 49 blocks!)
        self.med_pos = 0
        self.alpha512 = math.exp(-512.0 / (SR * 0.030))
        self.p_med = 0.0
        self.L_det2 = self.exp_reset

        # Branch 3 (4096-sample hop, gated integrated loudness + [-1.25, +0.75] deadband)
        self.acc4096_sum = 0.0
        self.acc4096_cnt = 0
        self.p_init = 10.0 ** ((self.exp_reset + 0.691) / 10.0)
        # Keep ring buffer of gated 4096-sample powers (pre-filled with N_init virtual blocks)
        self.det3_buf = [self.p_init] * 12
        self.det3_max = 180 # ~15.4 s
        self.L_det3 = self.exp_reset

        self.L_eff = self.exp_reset

    def _step_64(self, p64):
        self.sub_idx += 1
        # Update Branch 1 fast power
        self.p_fast = self.alpha64 * self.p_fast + (1.0 - self.alpha64) * p64
        L_f6 = 10.0 * math.log10(max(self.p_fast, 1e-12)) - 8.0
        if L_f6 >= self.L_det1:
            self.L_det1 = L_f6
            self.det1_hold = 38 # ~50 ms (38 * 64 = 2432 samples = 50.67 ms)
            self.det1_tau = 40.0
        else:
            if self.det1_hold > 0:
                self.det1_hold -= 1
            else:
                # Adaptive release: tau decays toward 0.5s when signal > -70 dBFS
                if L_f6 > -110.0:
                    a_t = math.exp(-64.0 / (SR * 0.625))
                    self.det1_tau = a_t * self.det1_tau + (1.0 - a_t) * 0.50
                c_rel = 1.0 - math.exp(-64.0 / (SR * self.det1_tau))
                self.L_det1 = self.L_det1 + c_rel * (max(L_f6, -120.0) - self.L_det1)

        # Accumulate 512-sample block
        self.acc512_sum += p64
        self.acc512_cnt += 1
        if self.acc512_cnt == 8:
            self._step_512(self.acc512_sum / 8.0)
            self.acc512_sum = 0.0
            self.acc512_cnt = 0

        self.L_eff = max(self.L_det1, self.L_det2, self.L_det3)

    def _step_512(self, p512):
        # Branch 2 sliding median of 98 blocks (49th largest = index 49)
        self.med_win[self.med_pos] = p512
        self.med_pos = (self.med_pos + 1) % len(self.med_win)
        s_win = sorted(self.med_win)
        p_m_in = s_win[len(s_win) // 2]
        self.p_med = self.alpha512 * self.p_med + (1.0 - self.alpha512) * p_m_in
        L_m3 = 10.0 * math.log10(max(self.p_med, 1e-12)) - 5.0
        if L_m3 >= self.L_det2:
            self.L_det2 = L_m3
        else:
            c2 = 1.0 - math.exp(-512.0 / (SR * 2.35))
            self.L_det2 = self.L_det2 + c2 * (max(L_m3, -120.0) - self.L_det2)

        # Accumulate 4096-sample block
        self.acc4096_sum += p512
        self.acc4096_cnt += 1
        if self.acc4096_cnt == 8:
            self._step_4096(self.acc4096_sum / 8.0)
            self.acc4096_sum = 0.0
            self.acc4096_cnt = 0

    def _step_4096(self, p4096):
        L_blk = 10.0 * math.log10(max(p4096, 1e-18)) - 0.691
        # Relative/absolute gate: only include blocks above -70 LKFS and L_det3 - 35 dB
        if L_blk > -70.0 and L_blk > self.L_det3 - 35.0:
            self.det3_buf.append(p4096)
            if len(self.det3_buf) > self.det3_max:
                self.det3_buf.pop(0)
            # Compute BS.1770 relative-gated (-10 LU) mean!
            p_ung = sum(self.det3_buf) / len(self.det3_buf)
            thresh = p_ung * 0.1 # -10 dB relative gate
            gated = [p for p in self.det3_buf if p >= thresh]
            p_gat = sum(gated) / len(gated) if gated else p_ung
            L_I = 10.0 * math.log10(max(p_gat, 1e-18)) - 0.691
            # Deadband [-1.25, +0.75] relative to L_I
            if L_I - 1.25 > self.L_det3:
                self.L_det3 = L_I - 1.25
            elif L_I + 0.75 < self.L_det3:
                self.L_det3 = L_I + 0.75

    def process(self, in_buf, block_size=512):
        n_frames = len(in_buf) // 2
        out = array.array("f", [0.0]) * (2 * n_frames)
        step = min(block_size, 512)
        for pos in range(0, n_frames, step):
            n = min(step, n_frames - pos)
            # Deinterleave block
            xL = (ctypes.c_float * n)(*(in_buf[2*(pos+i)] for i in range(n)))
            xR = (ctypes.c_float * n)(*(in_buf[2*(pos+i)+1] for i in range(n)))
            tL = (ctypes.c_float * n)(); tR = (ctypes.c_float * n)()
            wL = (ctypes.c_float * n)(); wR = (ctypes.c_float * n)()
            lib10.lsm_biquad_process_block(ctypes.byref(self.sc1L), xL, tL, n)
            lib10.lsm_biquad_process_block(ctypes.byref(self.sc1R), xR, tR, n)
            lib10.lsm_biquad_process_block(ctypes.byref(self.sc2L), tL, wL, n)
            lib10.lsm_biquad_process_block(ctypes.byref(self.sc2R), tR, wR, n)

            for i in range(n):
                wl = wL[i]; wr = wR[i]
                self.acc64_sum += wl * wl + wr * wr
                self.acc64_cnt += 1
                if self.acc64_cnt == 64:
                    self._step_64(self.acc64_sum / 64.0)
                    self.acc64_sum = 0.0
                    self.acc64_cnt = 0

            # Target gain for this block
            gdb = eval_bspline_curve(self.L_eff, 5.5, self.T, self.M, self.U, self.D)
            u = mp.f32(10.0 ** (gdb / 20.0))
            u_buf = (ctypes.c_float * n)(*([u] * n))
            g_buf = (ctypes.c_float * n)()
            lib10.lsm_biquad_process_block(ctypes.byref(self.g_bq), u_buf, g_buf, n)

            for i in range(n):
                dl = self.dL[self.dpos]; dr = self.dR[self.dpos]
                self.dL[self.dpos] = xL[i]; self.dR[self.dpos] = xR[i]
                self.dpos += 1
                if self.dpos == self.delay_len: self.dpos = 0
                g = g_buf[i]
                out[2*(pos+i)] = dl * g
                out[2*(pos+i)+1] = dr * g
        return out

for clip in ["speech", "music_synth", "system_sounds", "step_transients", "stepped_pink"]:
    p_in = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/00_in.f32"
    p_out = f"/Users/user/gravity/audio_investigation/stage_analysis/captures/{clip}_v100_Poff/01_Norm.f32"
    xin = oracle.read_f32(p_in)
    yref = oracle.read_f32(p_out)
    proc = NormProtoV1()
    ypred = proc.process(xin, block_size=512)
    res = oracle.compare_f32(yref, ypred)
    print(f"{clip:16s} (bs=512): {oracle.fmt_cmp('v1', res)}")
