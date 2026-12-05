#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>

static void run_ramp(const double c[5], const char *label) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[512], out[512];
    const float *ins[1] = {in}; float *outs[1] = {out};
    /* Warm to 1.0 */
    for (int i = 0; i < 512; i++) in[i] = 1.0f;
    for (int b = 0; b < 8; b++) vDSP_biquadm(st, ins, 1, outs, 1, 512);
    /* Simulate Test A blocks 0..24: constant -40 dB = 0.01, att=100ms, dt=512/48000, T=-50dB, R=2 */
    double dt = 512.0/48000.0, aa = exp(-dt/0.100);
    double env = 0.0;
    printf("=== %s ===\n", label);
    double prev = 0;
    for (int b = 0; b < 24; b++) {
        env = aa * env + (1.0 - aa) * 0.01;
        double lvl = 20.0 * log10(env + 1e-30);
        double cut = (lvl > -50.0) ? 0.5 * (lvl + 50.0) : 0.0;
        float gt = (float)pow(10.0, -cut / 20.0);
        for (int i = 0; i < 512; i++) in[i] = gt;
        vDSP_biquadm(st, ins, 1, outs, 1, 512);
        double avg = 0; for (int i = 0; i < 512; i++) avg += out[i]; avg /= 512.0;
        if (b >= 17) printf("  blk %2d: gt=%.7f  avg=%.7f  step=%+.7f\n", b, gt, avg, avg - prev);
        prev = avg;
    }
    vDSP_biquadm_DestroySetup(st);
}

int main(void) {
    double K = tan(M_PI*20.0/48000.0);
    double d1 = 1 + K/0.642 + K*K;
    double c642[5] = {(float)(K*K/d1), (float)(2*K*K/d1), (float)(K*K/d1), (float)(2*(K*K-1)/d1), (float)((1-K/0.642+K*K)/d1)};
    run_ramp(c642, "vDSP_biquadm Q=0.642 f32");

    double d2 = 1 + K/0.651 + K*K;
    double c651[5] = {(float)(K*K/d2), (float)(2*K*K/d2), (float)(K*K/d2), (float)(2*(K*K-1)/d2), (float)((1-K/0.651+K*K)/d2)};
    run_ramp(c651, "vDSP_biquadm Q=0.651 f32");

    /* Exact f64 reference */
    double c64[5] = {K*K/d1, 2*K*K/d1, K*K/d1, 2*(K*K-1)/d1, (1-K/0.642+K*K)/d1};
    double z1 = 1.0 - c64[0], z2 = c64[2] - c64[4], env = 0, dt = 512.0/48000.0, aa = exp(-dt/0.100), prev = 0;
    printf("=== Exact f64 Q=0.642 ===\n");
    for (int b = 0; b < 24; b++) {
        env = aa * env + (1.0 - aa) * 0.01;
        double lvl = 20.0 * log10(env + 1e-30);
        double cut = (lvl > -50.0) ? 0.5 * (lvl + 50.0) : 0.0;
        double gt = pow(10.0, -cut / 20.0);
        double avg = 0;
        for (int i = 0; i < 512; i++) {
            double y = c64[0]*gt + z1; z1 = c64[1]*gt - c64[3]*y + z2; z2 = c64[2]*gt - c64[4]*y;
            avg += y;
        }
        avg /= 512.0;
        if (b >= 17) printf("  blk %2d: gt=%.7f  avg=%.7f  step=%+.7f\n", b, gt, avg, avg - prev);
        prev = avg;
    }
    return 0;
}
