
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
