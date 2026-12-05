import sys, os, json, array, ctypes, math
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle
from stages.stage08_tone3 import _LIB, _Tone3SlotC

sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'

# 1. Inspect exact error on Tone1 noAR (system_sounds) by comparing oracle g_noar(t) vs our W=32 model!
# Better: test a 5-second clean C program that runs BOTH:
#   - Tone1 noAR with different detector formulas (e.g. peak-in-8, rms-in-8, |sc|->LP1->LP2, sc^2->LP1->LP2, gain_lin vs gain_db, AND exact 2-pole/1-pole LP on sc^2 BEFORE dB vs AFTER dB!)
#   - AND Tone2 with exact architecture: ALL STATIC FIRST (vDSP_biquadm), then dynamic slots (0, 2, 3, 8, 10, 13) where ONLY Slot 3 has AR(20/100) and slots 0,2,8,10,13 have noAR!
c_code = r'''
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const double PId = 3.14159265358979323846;
typedef struct { double b0, b1, b2, a1, a2, z1, z2; } Bq;
static inline double bq_step(Bq *f, double x) {
    double y = f->b0 * x + f->z1;
    f->z1 = f->b1 * x - f->a1 * y + f->z2;
    f->z2 = f->b2 * x - f->a2 * y;
    return y;
}
static void make_bp(Bq *f, double f0, double Q, double fs) {
    double K = tan(PId * f0 / fs), d = 1.0 + K / Q + K * K;
    f->b0 = (K / Q) / d; f->b1 = 0.0; f->b2 = -f->b0;
    f->a1 = 2.0 * (K * K - 1.0) / d; f->a2 = (1.0 - K / Q + K * K) / d;
    f->z1 = f->z2 = 0.0;
}
static void make_lp2(Bq *f, double fc, double Q, double fs) {
    double K = tan(PId * fc / fs), d = 1.0 + K / Q + K * K;
    f->b0 = (K * K) / d; f->b1 = 2.0 * f->b0; f->b2 = f->b0;
    f->a1 = 2.0 * (K * K - 1.0) / d; f->a2 = (1.0 - K / Q + K * K) / d;
    f->z1 = f->z2 = 0.0;
}
static void make_lp1(Bq *f, double fc, double fs) {
    double K = tan(PId * fc / fs), d = 1.0 + K;
    f->b0 = K / d; f->b1 = K / d; f->b2 = 0.0;
    f->a1 = (K - 1.0) / d; f->a2 = 0.0;
    f->z1 = f->z2 = 0.0;
}
static double soft_knee(double u, double W) {
    if (W <= 0.0) return u > 0.0 ? u : 0.0;
    if (u <= -0.5 * W) return 0.0;
    if (u >=  0.5 * W) return u;
    double t = u + 0.5 * W;
    return (t * t) / (2.0 * W);
}

// Test noAR: WHAT IF LP2(18.5 Hz) IS ON `sc^2` (NO, we tested that=22dB) vs
// WHAT IF `noAR` IS: `sc^2 -> LP2(fc_1) -> sqrt -> dB -> gain -> LP2(fc_2)` OR
// `|sc| -> LP2(fc_1) -> dB -> gain -> LP2(fc_2)` OR
// `sc` is 8-sample RMS -> `env_LP2(fc_1)` -> dB -> gain (Wait: earlier we only tested fc_1=18.5 with NO lp_g! What if `noAR` uses `LP2(18.5)` on `env` = `sqrt(LP_fast(sc^2))`?!)
// WAIT: Test ALL combinations of (pre_det -> post_lp) on Tone1 noAR!
void run_dyn15_gen(float *L, float *R, size_t n_frames, size_t bs, double fs,
                   double f0, double Q, double g_db_max, double ratio, double thresh_db,
                   double att_ms, double rel_ms, int ar_en,
                   int noar_mode, double p1, double fc_g, double kw_lo, double kw_hi, double g_off) {
    Bq bp_sc, bp_L, bp_R, lp_g, lp_d;
    make_bp(&bp_sc, f0, Q, fs);
    make_bp(&bp_L,  f0, Q, fs);
    make_bp(&bp_R,  f0, Q, fs);
    make_lp2(&lp_g, fc_g, 0.7071067811865476, fs);
    lp_g.z1 = (1.0 - lp_g.b0) * g_off;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * g_off;
    make_lp2(&lp_d, p1 > 0 ? p1 : 20.0, 0.7071067811865476, fs);

    double slope = 1.0 - 1.0 / ratio, max_cut = fabs(g_db_max);
    int is_down = (g_db_max < 0.0);

    if (ar_en) {
        double dt = (double)bs / fs;
        double a_att = (att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
        double a_rel = (rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;
        double env = 0.0;
        for (size_t pos = 0; pos < n_frames; pos += bs) {
            size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&bp_sc, (double)L[pos+k] + (double)R[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
            else           env = a_rel * env + (1.0 - a_rel) * rms;
            double lvl_db = 20.0 * log10(env + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
            double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
            double g_db = (is_down ? -clamped : clamped) + g_off;
            for (size_t k = 0; k < m; k++) {
                double gd = bq_step(&lp_g, g_db);
                double gl = pow(10.0, gd / 20.0);
                double xL = L[pos+k], xR = R[pos+k];
                L[pos+k] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
                R[pos+k] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
            }
        }
        return;
    }

    // noAR modes!
    if (noar_mode == 0) {
        // 8-sample RMS -> LP2(fc_g) on RMS! -> dB -> gain (NO LP on g!)
        // WAIT A SECOND! We NEVER tested 8-sample RMS -> LP2(18.5) on RMS -> dB -> gain!
        for (size_t pos = 0; pos < n_frames; pos += 8) {
            size_t m = (pos + 8 <= n_frames) ? 8 : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&bp_sc, (double)L[pos+k] + (double)R[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            for (size_t k = 0; k < m; k++) {
                double e = bq_step(&lp_d, rms); if (e < 0.0) e = 0.0;
                double lvl_db = 20.0 * log10(e + 1e-30) - 3.010299956639812;
                double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
                double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
                double g_db = (is_down ? -clamped : clamped) + g_off;
                double gl = pow(10.0, g_db / 20.0);
                double xL = L[pos+k], xR = R[pos+k];
                L[pos+k] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
                R[pos+k] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
            }
        }
    } else if (noar_mode == 1) {
        // 8-sample RMS -> LP2(p1) on RMS -> dB -> gain -> LP2(fc_g) on g_db!
        for (size_t pos = 0; pos < n_frames; pos += 8) {
            size_t m = (pos + 8 <= n_frames) ? 8 : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&bp_sc, (double)L[pos+k] + (double)R[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            for (size_t k = 0; k < m; k++) {
                double e = bq_step(&lp_d, rms); if (e < 0.0) e = 0.0;
                double lvl_db = 20.0 * log10(e + 1e-30) - 3.010299956639812;
                double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
                double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
                double g_db = (is_down ? -clamped : clamped) + g_off;
                double gd = bq_step(&lp_g, g_db);
                double gl = pow(10.0, gd / 20.0);
                double xL = L[pos+k], xR = R[pos+k];
                L[pos+k] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
                R[pos+k] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
            }
        }
    } else if (noar_mode == 2) {
        // Sliding-window RMS (W = (int)p1) -> dB -> gain -> LP2(fc_g) on g_db!
        int W = (int)p1;
        double *ring = (double*)calloc((size_t)W, sizeof(double));
        double rsum = 0.0; int ridx = 0;
        for (size_t i = 0; i < n_frames; i++) {
            double xL = L[i], xR = R[i];
            double sc = bq_step(&bp_sc, xL + xR);
            double v = sc * sc;
            rsum += v - ring[ridx]; ring[ridx] = v;
            if (++ridx >= W) ridx = 0;
            if (rsum < 0.0) rsum = 0.0;
            double lvl_db = 10.0 * log10(rsum / (double)W + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
            double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
            double g_db = (is_down ? -clamped : clamped) + g_off;
            double gd = bq_step(&lp_g, g_db);
            double gl = pow(10.0, gd / 20.0);
            L[i] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
            R[i] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
        }
        free(ring);
    } else if (noar_mode == 3) {
        // Sub-block RMS (sub = (int)p1) -> dB -> gain -> LP2(fc_g) on g_db!
        size_t sub = (size_t)p1;
        for (size_t pos = 0; pos < n_frames; pos += sub) {
            size_t m = (pos + sub <= n_frames) ? sub : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&bp_sc, (double)L[pos+k] + (double)R[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            double lvl_db = 20.0 * log10(rms + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
            double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
            double g_db = (is_down ? -clamped : clamped) + g_off;
            for (size_t k = 0; k < m; k++) {
                double gd = bq_step(&lp_g, g_db);
                double gl = pow(10.0, gd / 20.0);
                double xL = L[pos+k], xR = R[pos+k];
                L[pos+k] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
                R[pos+k] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
            }
        }
    } else {
        // noar_mode == 4: 1-pole on sc^2 (tau_ms = p1) -> dB -> gain -> LP2(fc_g) on g_db!
        double a = exp(-1.0 / (fs * p1 * 1e-3));
        double pwr = 0.0;
        for (size_t i = 0; i < n_frames; i++) {
            double xL = L[i], xR = R[i];
            double sc = bq_step(&bp_sc, xL + xR);
            pwr = a * pwr + (1.0 - a) * (sc * sc);
            double lvl_db = 10.0 * log10(pwr + 1e-30) - 3.010299956639812;
            double cut = slope * soft_knee(lvl_db - thresh_db, kw_lo);
            double clamped = max_cut - soft_knee(max_cut - cut, kw_hi);
            double g_db = (is_down ? -clamped : clamped) + g_off;
            double gd = bq_step(&lp_g, g_db);
            double gl = pow(10.0, gd / 20.0);
            L[i] = (float)(xL + (gl - 1.0) * bq_step(&bp_L, xL));
            R[i] = (float)(xR + (gl - 1.0) * bq_step(&bp_R, xR));
        }
    }
}

void run_dyn17_noar(float *L, float *R, size_t n_frames, size_t bs, double fs,
                    double f0, double g_db_max, double ratio, double thresh_db,
                    int noar_mode, double p1, double fc_g, double kw_lo, double kw_hi, double g_off, int sc_ord) {
    Bq sc_lp, lp_g;
    if (sc_ord == 1) make_lp1(&sc_lp, f0, fs);
    else             make_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    double max_boost = (g_db_max > 0.0) ? g_db_max : 0.0;
    double init_g = max_boost + g_off;
    make_lp2(&lp_g, fc_g, 0.7071067811865476, fs);
    lp_g.z1 = (1.0 - lp_g.b0) * init_g;
    lp_g.z2 = (lp_g.b2 - lp_g.a2) * init_g;

    double slope = 1.0 - 1.0 / ratio;
    double K = 2.0 * tan(PId * f0 / fs);
    double zL = 0.0, zR = 0.0;

    if (noar_mode == 3) {
        size_t sub = (size_t)p1;
        for (size_t pos = 0; pos < n_frames; pos += sub) {
            size_t m = (pos + sub <= n_frames) ? sub : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = bq_step(&sc_lp, (double)L[pos+k] + (double)R[pos+k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            double lvl_db = 20.0 * log10(rms + 1e-30) - 3.010299956639812;
            double boost = slope * soft_knee(thresh_db - lvl_db, kw_lo);
            double clamped = max_boost - soft_knee(max_boost - boost, kw_hi);
            double g_db = clamped + g_off;
            for (size_t k = 0; k < m; k++) {
                double gd = bq_step(&lp_g, g_db);
                double G = pow(10.0, gd / 20.0);
                double Kp = K / G, d = 1.0 + Kp;
                double b0 = (1.0 + K) / d, b1 = (K - 1.0) / d, a1 = (Kp - 1.0) / d;
                double xL = L[pos+k], xR = R[pos+k];
                double yL = b0*xL + zL; zL = b1*xL - a1*yL;
                double yR = b0*xR + zR; zR = b1*xR - a1*yR;
                L[pos+k] = (float)yL; R[pos+k] = (float)yR;
            }
        }
    } else {
        double a = exp(-1.0 / (fs * p1 * 1e-3));
        double pwr = 0.0;
        for (size_t i = 0; i < n_frames; i++) {
            double xL = L[i], xR = R[i];
            double sc = bq_step(&sc_lp, xL + xR);
            pwr = a * pwr + (1.0 - a) * (sc * sc);
            double lvl_db = 10.0 * log10(pwr + 1e-30) - 3.010299956639812;
            double boost = slope * soft_knee(thresh_db - lvl_db, kw_lo);
            double clamped = max_boost - soft_knee(max_boost - boost, kw_hi);
            double g_db = clamped + g_off;
            double gd = bq_step(&lp_g, g_db);
            double G = pow(10.0, gd / 20.0);
            double Kp = K / G, d = 1.0 + Kp;
            double b0 = (1.0 + K) / d, b1 = (K - 1.0) / d, a1 = (Kp - 1.0) / d;
            double yL = b0*xL + zL; zL = b1*xL - a1*yL;
            double yR = b0*xR + zR; zR = b1*xR - a1*yR;
            L[i] = (float)yL; R[i] = (float)yR;
        }
    }
}
'''
open(f'{sc}/dyn_gen.c', 'w').write(c_code)
os.system(f'clang -O2 -shared -fPIC -o {sc}/libdyn_gen.dylib {sc}/dyn_gen.c -lm')
lib_d = ctypes.CDLL(f'{sc}/libdyn_gen.dylib')
lib_d.run_dyn15_gen.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double
]
lib_d.run_dyn17_noar.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int
]
lib2 = ctypes.CDLL(f'{sc}/libbqm2_wrap.dylib')
lib2.run_bqm2_from_4ch.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
                                   ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                                   ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

# 1. Test Tone1 noAR with sub-block RMS (sub=8, 32, 64, 512) & 8-sample RMS -> LP2(18.5) on env!
cap1 = '/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff'
x1 = oracle.read_f32(f'{cap1}/02_VirtBass.f32')
y1_noar = oracle.run_box('Tone1', x1, in_ch=2, block_size=512, overrides=[('Tone1', 618, 0.0)])
y1_hp3  = oracle.run_box('Tone1', x1, in_ch=2, block_size=512, overrides=[('Tone1', 24, 1.0)])
nf1 = len(x1) // 2
print("=== 1. Tone1 noAR (p618=0) architecture check ===")
for name, m, p1, fcg in [
    ("m0: rms8 -> LP2(18.5) on env",        0, 18.5, 18.5),
    ("m0: rms8 -> LP2(15.0) on env",        0, 15.0, 18.5),
    ("m1: rms8 -> LP2(50) env -> LP2(18.5)",1, 50.0, 18.5),
    ("m1: rms8 -> LP2(100) env -> LP2(18.5)",1, 100.0, 18.5),
    ("m3: sub_rms(8) -> LP2(18.5)",         3, 8.0, 18.5),
    ("m3: sub_rms(32) -> LP2(18.5)",        3, 32.0, 18.5),
    ("m3: sub_rms(64) -> LP2(18.5)",        3, 64.0, 18.5),
    ("m3: sub_rms(512) -> LP2(18.5)",       3, 512.0, 18.5),
    ("m4: 1pole sc^2(0.3ms) -> LP2(18.5)",  4, 0.3, 18.5),
]:
    L = array.array('f', y1_hp3[0::2]); R = array.array('f', y1_hp3[1::2])
    pL = (ctypes.c_float * nf1).from_buffer(L); pR = (ctypes.c_float * nf1).from_buffer(R)
    lib_d.run_dyn15_gen(pL, pR, nf1, 512, 48000.0, 574.7650146484375, 1.6, -6.0, 2.0, -25.7483, 100.0, 200.0, 0, m, p1, fcg, 4.0, 2.0, 0.1178)
    pred = array.array('f', [0.0]*len(x1)); pred[0::2] = L; pred[1::2] = R
    cmp = oracle.compare_f32(y1_noar[2048*2:], pred[2048*2:])
    print(f"  {name:40s}: SNR={cmp['snr_db']:6.2f} dB max_abs={cmp['max_abs']:.5f}")

# 2. Now test FULL Tone2 (ALL STATIC FIRST, then dynamic slots 0,2,3,8,10,13 with ONLY Slot 3 having AR!) across mvsc=0.25..1.00!
intro = json.load(open('/Users/user/gravity/audio_investigation/universal_analysis/introspect/AID37_general.json'))
box = next(b for b in intro['boxes'] if b['name'] == 'Tone2')
params = {int(p['id']): float(p['val']) for p in box['params']}
aux_recs = []
for i in range(10):
    b = 516 + i * 10
    if int(round(params[b+1])) & 2:
        aux_recs.append({
            'target': int(round(params[b+0])), 'A': params[b+2], 'B': params[b+3],
            'B_gain': params[b+4], 'B_freq': params[b+5],
            'M_en': int(round(params[b+6])), 'M': params[b+7], 'M_gain': params[b+8], 'M_freq': params[b+9],
        })
def morph(s, g_A, f_A, v):
    rec = next((r for r in aux_recs if r['target'] == s), None)
    if rec is None: return g_A, f_A
    A, B, g_B, f_B = rec['A'], rec['B'], rec['B_gain'], rec['B_freq']
    if v <= A: return g_A, f_A
    if v >= B: return g_B, f_B
    if rec['M_en']:
        M, g_M, f_M = rec['M'], rec['M_gain'], rec['M_freq']
        if v <= M: t = (v-A)/(M-A); return g_A+t*(g_M-g_A), f_A*((f_M/f_A)**t)
        t = (v-M)/(B-M); return g_M+t*(g_B-g_M), f_M*((f_B/f_M)**t)
    t = (v-A)/(B-A); return g_A+t*(g_B-g_A), f_A*((f_B/f_A)**t)

print("\n=== 2. Full Tone2 (ALL STATIC FIRST, exact per-slot AR triplets!) across mvsc=0.25..1.00 ===")
for nm, p1, sco, label in [
    (4, 0.3, 1, "noAR=1pole(0.3ms), sc17=LP1"),
    (4, 0.3, 2, "noAR=1pole(0.3ms), sc17=LP2"),
    (3, 32.0, 2, "noAR=sub32, sc17=LP2"),
    (3, 512.0, 2, "noAR=sub512, sc17=LP2"),
]:
    res = []
    for vtag, v in [("v025", 0.25), ("v050", 0.50), ("v075", 0.75), ("v100", 1.00)]:
        cap = f'/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_{vtag}_Poff'
        x2 = oracle.read_f32(f'{cap}/04_XTC.f32')
        y_ref = oracle.read_f32(f'{cap}/05_Tone2.f32')
        nf = len(x2) // 2
        L = array.array('f', x2[0::2]); R = array.array('f', x2[1::2])
        pL = (ctypes.c_float * nf).from_buffer(L); pR = (ctypes.c_float * nf).from_buffer(R)
        tmpL = array.array('f', [0.0]*nf); tmpR = array.array('f', [0.0]*nf)
        ptL = (ctypes.c_float * nf).from_buffer(tmpL); ptR = (ctypes.c_float * nf).from_buffer(tmpR)
        active = [s for s in range(50) if int(round(params[14+s*10])) & 2]
        stat = [s for s in active if int(round(params[14+s*10+1])) not in (15, 17)]
        dyns = [s for s in active if int(round(params[14+s*10+1])) in (15, 17)]
        # Static cascade first!
        c_slots = (_Tone3SlotC * len(stat))()
        for idx, s in enumerate(stat):
            base = 14 + s*10; g, f0 = morph(s, params[base+2], params[base+3], v)
            c_slots[idx].state = 3; c_slots[idx].type = int(round(params[base+1]))
            c_slots[idx].gain_db = g; c_slots[idx].f0 = f0
            c_slots[idx].f1_q = params[base+4]; c_slots[idx].f2_order = params[base+5]
            c_slots[idx].f3 = params[base+6]; c_slots[idx].ch_mask = int(round(params[base+7]))
        coeffs = (ctypes.c_double * (128*20))()
        nsec = _LIB.tone3_build_coeffs(c_slots, len(stat), 10, 1, 48000.0, coeffs, 128)
        lib2.run_bqm2_from_4ch(coeffs, nsec, pL, pR, ptL, ptR, nf)
        L[:] = tmpL; R[:] = tmpR
        # Dynamic slots in strict slot order, indexed k=0..5 for AR triplets p616 + 3*k!
        for k, s in enumerate(dyns):
            base = 14 + s*10; tp = int(round(params[base+1]))
            g, f0 = morph(s, params[base+2], params[base+3], v)
            att = params[616 + 3*k]; rel = params[617 + 3*k]; ar_en = int(round(params[618 + 3*k]))
            if tp == 15:
                lib_d.run_dyn15_gen(pL, pR, nf, 512, 48000.0, f0, params[base+4], g, params[base+5], params[base+6],
                                    att, rel, ar_en, nm, p1, 18.5, 4.0, 2.0, 0.1178)
            else:
                lib_d.run_dyn17_noar(pL, pR, nf, 512, 48000.0, f0, g, params[base+5], params[base+6],
                                     nm, p1, 18.5, 4.0, 2.0, 0.1178, sco)
        out = array.array('f', [0.0]*len(x2)); out[0::2] = L; out[1::2] = R
        cmp = oracle.compare_f32(y_ref, out)
        res.append(f"{vtag}:{cmp['snr_db']:5.2f}dB({cmp['max_abs']:.3f})")
    print(f"  {label:30s}: " + " | ".join(res))
