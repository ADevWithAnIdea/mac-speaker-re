import sys, os, json, array, math, ctypes
sys.path.insert(0, '/Users/user/gravity/audio_investigation/bitexact_reimpl')
import oracle

# 1. Probe Tone1 Slot 0 alone (disable Slot 1 via p24=1) on impulse at block_size=512 and bs=1!
n = 256
imp = array.array('f', [0.0] * (n * 2))
imp[0] = 1.0; imp[1] = 1.0
# Wait: remember startup crossfade for frames 0..1920! Put impulse at frame 2048!
N = 4096
imp_d = array.array('f', [0.0] * (N * 2))
imp_d[2048 * 2 + 0] = 1.0
imp_d[2048 * 2 + 1] = 1.0

out_s0 = oracle.run_box('Tone1', imp_d, in_ch=2, block_size=512, overrides=[('Tone1', 24, 1.0)])
h_s0 = [out_s0[(2048 + i) * 2] for i in range(512)]
h_s0_r = [out_s0[(2048 + i) * 2 + 1] for i in range(512)]
print("Tone1 Slot 0 L==R:", h_s0 == h_s0_r, "first 6:", [f"{x:.9f}" for x in h_s0[:6]])

# Compare with our stage08_tone3 design_butterworth(90.0, 3, is_hp=1) run through 2-ch vDSP_biquadm!
# Compile tiny 2ch vDSP_biquadm helper
c_code = r'''
#include <Accelerate/Accelerate.h>
#include <math.h>
void run_hp3(double fs, float f0, int mode, const float *inL, const float *inR, float *outL, float *outR, size_t n) {
    const double PId = 3.14159265358979323846;
    double K = tan(PId * (double)f0 / fs);
    double c = 2.0 * sin(PId / 6.0); // = 1.0!
    double d2 = 1.0 + c * K + K * K;
    float a1_2 = (float)(2.0 * (K * K - 1.0) / d2);
    float a2_2 = (float)((1.0 - c * K + K * K) / d2);
    float b0_2 = ((1.0f + a2_2) - a1_2) * 0.25f;
    float b1_2 = -2.0f * b0_2;

    double d1 = 1.0 + K;
    float a1_1 = (float)((K - 1.0) / d1);
    float b0_1 = (1.0f - a1_1) * 0.5f;
    float b1_1 = -b0_1;

    // 2 sections, 2 channels: [s0c0, s0c1, s1c0, s1c1]
    double coeffs[2 * 2 * 5];
    int ord = mode; // 0: 2nd then 1st; 1: 1st then 2nd
    for (int ch = 0; ch < 2; ch++) {
        double *p0 = coeffs + (ord == 0 ? 0 : 10) + ch * 5;
        double *p1 = coeffs + (ord == 0 ? 10 : 0) + ch * 5;
        p0[0]=b0_2; p0[1]=b1_2; p0[2]=b0_2; p0[3]=a1_2; p0[4]=a2_2;
        p1[0]=b0_1; p1[1]=b1_1; p1[2]=0.0;  p1[3]=a1_1; p1[4]=0.0;
    }
    vDSP_biquadm_Setup s = vDSP_biquadm_CreateSetup(coeffs, 2, 2);
    const float *ins[2] = {inL, inR};
    float *outs[2] = {outL, outR};
    vDSP_biquadm(s, ins, 1, outs, 1, n);
    vDSP_biquadm_DestroySetup(s);
}
'''
sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
open(f'{sc}/t_hp3.c', 'w').write(c_code)
os.system(f'clang -O2 -ffp-contract=off -shared -fPIC -framework Accelerate -o {sc}/libt_hp3.dylib {sc}/t_hp3.c -lm')
lib = ctypes.CDLL(f'{sc}/libt_hp3.dylib')
lib.run_hp3.argtypes = [ctypes.c_double, ctypes.c_float, ctypes.c_int,
                        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]

inL = (ctypes.c_float * 512)(); inL[0] = 1.0
inR = (ctypes.c_float * 512)(); inR[0] = 1.0
outL = (ctypes.c_float * 512)(); outR = (ctypes.c_float * 512)()
for mode in [0, 1]:
    lib.run_hp3(48000.0, 90.0, mode, inL, inR, outL, outR, 512)
    diffs = sum(1 for i in range(512) if outL[i] != h_s0[i])
    mx = max(abs(outL[i] - h_s0[i]) for i in range(512))
    print(f"HP3 mode={mode} (0=2nd+1st, 1=1st+2nd): diffs={diffs}/512 max_abs={mx:.3e}")
