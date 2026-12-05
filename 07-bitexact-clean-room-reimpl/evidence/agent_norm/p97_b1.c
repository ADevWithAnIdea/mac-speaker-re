
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

void run_b1_v2(const float *in2, float *out_L, int n_frames, int bs, double L_init, int variant) {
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
    int hop_cnt = 0;

    for (int pos = 0; pos < n_frames; pos += bs) {
        int n = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        for (int i = 0; i < n; i++) { xL[i] = in2[2*(pos+i)]; xR[i] = in2[2*(pos+i)+1]; }
        if (chunk == 1) { memset(d0, 0, sizeof(d0)); memset(d1, 0, sizeof(d1)); }
        vDSP_biquad(setup, d0, xL, 1, wL, 1, n);
        vDSP_biquad(setup, d1, xR, 1, wR, 1, n);

        /*
         * Test exact relationship between chunk size n (bs) and tau / L_det1:
         * 10: L_det1 at sidx%64==0; tau updates ONCE at end of chunk (when hop_cnt>=64) with Euler (dt=hop_cnt/sr) AFTER L_det1
         * 11: L_det1 at sidx%64==0; tau updates ONCE at end of chunk (when hop_cnt>=64) with Euler (dt=hop_cnt/sr) BEFORE a final? Wait: if chunk 0 had Lf8>-70 at end!
         * 12: BOTH tau (Euler) & L_det1 (1-exp(-dt/tau)) update ONCE per chunk at end of chunk (using p_fast at i=n-1), when hop_cnt>=64!
         * 13: Same as 12, EXCEPT tau updates AFTER L_det1!
         * 14: Same as 12, EXCEPT p_fast sampled at last sidx%64==0 (i=n-64) AND tau updates AFTER L_det1!
         * 15: Same as 10, EXCEPT tau updates BEFORE the loop? Wait: if chunk 0 has p_fast==0 before loop, what if tau updates whenever ANY hop64 in chunk had Lf8>-70, at end of chunk, with Euler!
         * 16: What if tau updates at sidx%64==0 using dt = (n>=64 ? n : 64)/sr? NO, that would be 8x too fast!
         *     Wait: what if tau updates at chunk boundary using a = 1 - dt/0.64 vs a = exp(-dt/0.64), AND what if L_det1 uses p_fast at i=n-1 (end of chunk)?
         * 17: Look at var=6 in p96: bs128=-0.0051, bs256=-0.0085, bs512=-0.0090.
         *     In var=6, chunk 0 updated tau at i=n-64 (t = n-64) using dt=n/sr, whereas at bs=64 chunk 0 had i=0 (p_fast=0, SKIPPED!).
         *     What if on chunk 0, we check i=0 for bs=64 vs i=n-64 for bs=512?
         *     WAIT: in var=6 at bs=64, chunk 0 had sidx=0 -> Lf8=-128 -> SKIPPED chunk 0 (1 hop = 64 samples).
         *     At bs=512, chunk 0 had sidx=448 -> Lf8>-70 -> DID NOT SKIP chunk 0 (8 hops = 512 samples)!!
         *     Try skipping when Lf8 <= -70 at i=0 vs checking p_fast after sample 0!
         * 18: tau updates at sidx%64==0? Wait: why did bs=64 give 0.00004 dB in var=1?!
         *     In var=1 at bs=64, L_det1 updated at sidx%64==0 AND tau updated at sidx%64==0 (Euler dt=64/sr)!
         *     Wait: in var=1 at bs=512, chunk 0 skipped tau at i=0 (1 whole 512 chunk = 0.01067s -> +0.090 dB!),
         *     AND if chunk 0 did NOT skip tau, +0.0814 - 0.090 = -0.0086 dB!! SAME AS var=6!!
         *     HOLD ON! Why did BOTH var=1 (with chunk 0 fixed) AND var=6 give -0.009 dB at bs=512?!
         *     TEST: tau updates with Euler dt=n/sr ONLY AFTER L_det1 (i.e. at end of chunk), vs tau = tau * (1 - dt/0.64) + 0.064*(dt/0.64),
         *     vs L_det1 updating at sidx%64==0 while tau updates at end of chunk!
         */
        int any_active = 0;
        for (int i = 0; i < n; i++) {
            float pf_in = wL[i]*wL[i] + wR[i]*wR[i];
            p_fast = fmaf(a_pf, p_fast, b_pf * pf_in);
            if ((sidx & 63ULL) == 0) {
                double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                double Lf8 = Lf1 - 7.0;
                if (Lf8 > -70.0) any_active = 1;
                if (variant == 10 || variant == 11) {
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-(64.0/sr)/tau)) * (Lf1 - L_det1);
                } else if (variant == 14) {
                    if (n < 64 || i + 64 >= n) {
                        double dt = (n >= 64 ? (double)n : 64.0) / sr;
                        if (Lf8 >= L_det1) L_det1 = Lf8;
                        else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-dt / tau)) * (Lf1 - L_det1);
                        if (Lf8 > -70.0) tau = tau + (dt / 0.64) * (0.064 - tau);
                    }
                }
            }
            sidx++;
        }
        hop_cnt += n;
        if (hop_cnt >= 64) {
            double dt = (double)hop_cnt / sr;
            double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
            double Lf8 = Lf1 - 7.0;
            if (variant == 10) {
                if (Lf8 > -70.0) tau = tau + (dt / 0.64) * (0.064 - tau);
            } else if (variant == 11) {
                if (any_active) tau = tau + (dt / 0.64) * (0.064 - tau);
            } else if (variant == 12) {
                if (Lf8 > -70.0) tau = tau + (dt / 0.64) * (0.064 - tau);
                if (Lf8 >= L_det1) L_det1 = Lf8;
                else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-dt / tau)) * (Lf1 - L_det1);
            } else if (variant == 13) {
                if (Lf8 >= L_det1) L_det1 = Lf8;
                else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-dt / tau)) * (Lf1 - L_det1);
                if (Lf8 > -70.0) tau = tau + (dt / 0.64) * (0.064 - tau);
            } else if (variant == 15) {
                /* Wait: what if tau ONLY updates during RELEASE (Lf1 < L_det1) or when Lf8 > -70 AND AFTER? No, earlier we proved tau updates during attack! */
                /* What if tau = max(0.064, tau * (1 - dt/0.64))? Check! */
                if (Lf8 > -70.0) {
                    tau = tau * (1.0 - dt / 0.64);
                    if (tau < 0.064) tau = 0.064;
                }
                if (Lf8 >= L_det1) L_det1 = Lf8;
                else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-dt / tau)) * (Lf1 - L_det1);
            } else if (variant == 16) {
                /* What if tau = tau / (1 + dt/0.64) ? No, that's slower (T_eff > 0.64). */
                /* What if tau updates at chunk end with float32? */
                float tauf = (float)tau;
                float af = (float)(dt / 0.64);
                if (Lf8 > -70.0) tauf = tauf + af * (0.064f - tauf);
                tau = (double)tauf;
                if (Lf8 >= L_det1) L_det1 = Lf8;
                else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-dt / tau)) * (Lf1 - L_det1);
            }
            hop_cnt = 0;
        }
        for (int i = 0; i < n; i++) out_L[pos+i] = (float)L_det1;
        chunk++;
    }
    vDSP_biquad_DestroySetup(setup);
}
