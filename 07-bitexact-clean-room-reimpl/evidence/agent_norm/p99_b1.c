
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

void run_b1_v4(const float *in2, float *out_L, int n_frames, int bs, double L_init, int variant) {
    double sr = 48000.0;
    double sc[10];
    sc[0]=(float)1.53512485958697; sc[1]=(float)-2.69169618940638; sc[2]=(float)1.19839281085285;
    sc[3]=(float)-1.69065929318241; sc[4]=(float)0.73248077421585;
    double k = tan(M_PI * 80.0 / sr);
    double nm = 1.0 / (1.0 + sqrt(2.0)*k + k*k);
    sc[5]=(float)nm; sc[6]=(float)(-2.0*nm); sc[7]=(float)nm;
    sc[8]=(float)(2.0*(k*k-1.0)*nm); sc[9]=(float)((1.0-sqrt(2.0)*k+k*k)*nm);
    vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(sc, 2);
    float d0[6]={0}, d1[6]={0};
    float xL[512], xR[512], wL[512], wR[512];
    float a_pf = (float)exp(-1.0 / (sr * 0.030));
    float b_pf = 1.0f - a_pf;
    float p_fast = 0.0f;
    double L_det1 = L_init;
    double tau = 64.0;
    uint64_t sidx = 0;
    int chunk = 0;

    for (int pos = 0; pos < n_frames; pos += bs) {
        int n = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        for (int i = 0; i < n; i++) { xL[i] = in2[2*(pos+i)]; xR[i] = in2[2*(pos+i)+1]; }
        if (chunk == 1) { memset(d0, 0, sizeof(d0)); memset(d1, 0, sizeof(d1)); }
        vDSP_biquad(setup, d0, xL, 1, wL, 1, n);
        vDSP_biquad(setup, d1, xR, 1, wR, 1, n);

        int tau_done = 0;
        for (int i = 0; i < n; i++) {
            float pf_in = wL[i]*wL[i] + wR[i]*wR[i];
            p_fast = fmaf(a_pf, p_fast, b_pf * pf_in);
            if ((sidx & 63ULL) == 0ULL) {
                double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                double Lf8 = Lf1 - 7.0;
                if (variant == 1 && !tau_done && Lf8 > -70.0) {
                    double dt_t = (n >= 64 ? (double)n : 64.0) / sr;
                    tau = tau + (dt_t / 0.64) * (0.064 - tau);
                    tau_done = 1;
                }
                if (Lf8 >= L_det1) {
                    L_det1 = Lf8;
                } else if (Lf1 < L_det1) {
                    double dt_l = 64.0 / sr;
                    L_det1 += (1.0 - exp(-dt_l / tau)) * (Lf1 - L_det1);
                }
                if (variant == 2 && !tau_done && Lf8 > -70.0) {
                    double dt_t = (n >= 64 ? (double)n : 64.0) / sr;
                    tau = tau + (dt_t / 0.64) * (0.064 - tau);
                    tau_done = 1;
                }
            }
            sidx++;
        }
        for (int i = 0; i < n; i++) out_L[pos+i] = (float)L_det1;
        chunk++;
    }
    vDSP_biquad_DestroySetup(setup);
}
