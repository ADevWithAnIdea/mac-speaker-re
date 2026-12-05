
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

void run_b1_v3(const float *in2, float *out_L, int n_frames, int bs, double L_init, int variant) {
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
         * v=20: var=12 (chunk end when hop_cnt>=64, Euler tau BEFORE L_det1, L_det1 exp)
         * v=21: chunk end when hop_cnt>=64, tau updates with 1/(1+dt/0.64)? No, wait:
         *       What if tau updates with: double c = 1 - exp(-dt/tau_ad) vs dt/0.64?
         *       Wait: what if in var=12, L_det1 updates at sidx%64==0, while tau updates BEFORE the sidx%64 loop (at chunk start using end-of-chunk active? No, check!)
         * v=22: Sample-by-sample p_fast; at sidx%64==0, L_det1 updates with 1-exp(-(64/sr)/tau);
         *       and BEFORE the chunk's 64-hops, tau updates ONCE per chunk when hop_cnt>=64 with Euler dt=hop_cnt/sr (if L_f8 > -70)!
         * v=23: Same as v=20, EXCEPT using p_fast sampled at i = n - 64 (last 64-aligned) instead of i = n - 1!
         * v=24: Same as v=20, EXCEPT using T_ad = 0.641 vs 0.640? Wait: check why v=20 had -0.0114 at ALL bs!
         *       WAIT A SECOND! In v=20, at chunk 0 (bs=64), p_fast at i=63 is > 0, so tau updated at chunk 0 AND L_det1 updated at chunk 0.
         *       What is L_det1 at b=10 (peak of 0 dBFS burst) in v=20 vs Oracle?!
         *       In v=20, L_det1 is updated at i=5119 (end of 0 dBFS), whereas in Oracle L_det1 is updated at i=5056 (sidx%64==0)!!
         *       That's 63 samples earlier = 0.001333 s -> check b=10!
         * v=25: v=20 EXCEPT p_fast is sampled at i=n-64 (so peak is at 5056) AND tau updates ONCE per chunk (dt=max(n,64)/sr) BEFORE L_det1 (ONLY if Lf8 > -70 at i=n-64)
         * v=26: What if tau updates with Euler dt=n/sr at EVERY chunk (even bs=32? No, Oracle bs=16==bs=32==bs=64!)
         *       WAIT A SECOND!! Look at var=6 in p96:
         *       bs32 = 0.00004 dB, bs64 = 0.00004 dB!!
         *       AND bs128 = -0.0051, bs256 = -0.0085, bs512 = -0.0090!!
         *       WHY did bs32/64 get 0.00004 dB and bs128/256/512 get -0.005/-0.0085/-0.0090?!
         *       CHECK: at bs=64, L_det1 updated at sidx=0, 64, 128, ..., 5056, 5120 (peak at 5120? Wait: at sidx=5120, amp just switched to a24, p_fast is STILL at 0 dBFS peak!!).
         *       At bs=512, var=6 updated at sidx=448, 960, ..., 4544, 5056, 5568 — IT MISSED sidx=5120 (64 samples AFTER 5056)!!
         *       At bs=512, L_det1 peaked at 5056 instead of 5120! Between 5056 and 5120 (64 samples), p_fast STILL rose by +0.009 dB (or stayed at peak 64 samples longer)!!
         *       TEST v=27: L_det1 updates at sidx%64==0, AND tau updates ONCE per chunk at sidx%64==0 (specifically at the LAST 64-hop of the chunk, or at chunk start with any_active? Wait: check tau updating BEFORE the chunk's first hop vs at the last hop, skipping when sidx==0!)
         */
        for (int i = 0; i < n; i++) {
            float pf_in = wL[i]*wL[i] + wR[i]*wR[i];
            p_fast = fmaf(a_pf, p_fast, b_pf * pf_in);
            if (variant == 22) {
                if ((sidx & 63ULL) == 0) {
                    double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                    double Lf8 = Lf1 - 7.0;
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-(64.0/sr)/tau)) * (Lf1 - L_det1);
                }
            } else if (variant == 27) {
                /* Wait: what if tau updates BEFORE L_det1 at EVERY sidx%64==0, EXCEPT its dt is max(n,64)/sr?! NO, that would be 8x faster! */
                /* Instead: tau updates ONCE per chunk when i == 0 (if n >= 64) OR (sidx & 63)==0 (if n < 64), USING p_fast at i==0? No, at chunk 0 p_fast(0)==0! */
                /* Wait: what if tau updates ONCE per chunk at i == 0 (when n>=64) BEFORE the loop, using PREVIOUS chunk's end p_fast? No, let's check v=28: tau updates ONCE per chunk at sidx>0 && i==0 (for n>=64) or (sidx&63)==0 (for n<64), with Euler dt=max(n,64)/sr, AND L_det1 updates at sidx%64==0! */
            }
            if (variant == 28) {
                if ((sidx & 63ULL) == 0) {
                    double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                    double Lf8 = Lf1 - 7.0;
                    if (n < 64 || i == 64 || (chunk > 0 && i == 0)) {
                        /* On chunk 0 with n>=64, update at i=64 (first active); on chunk>0, update at i=0! */
                        double dt_t = (n >= 64 ? (double)n : 64.0) / sr;
                        if (Lf8 > -70.0) tau = tau + (dt_t / 0.64) * (0.064 - tau);
                    }
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-(64.0/sr)/tau)) * (Lf1 - L_det1);
                }
            } else if (variant == 29) {
                /* Wait: what if tau updates at sidx%64==0 (EVERY 64 samples, NOT once per chunk!), with Euler dt=64/sr — NO, we know bs=512 != bs=64! */
                /* Wait: WHY did Oracle bs=512 != bs=64?!
                 * Let's test if tau updates ONCE PER CHUNK (dt = max(n, 64)/sr) with Euler:
                 * At chunk start (before loop) if L_f8_prev > -70? No, if we check Lf8 at EACH sidx%64==0, and ONCE per chunk (on the FIRST sidx%64==0 with Lf8 > -70) we do tau += (dt/0.64)*(0.064 - tau)! */
                if ((sidx & 63ULL) == 0) {
                    double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
                    double Lf8 = Lf1 - 7.0;
                    if (Lf8 >= L_det1) L_det1 = Lf8;
                    else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-(64.0/sr)/tau)) * (Lf1 - L_det1);
                }
            }
            sidx++;
        }
        hop_cnt += n;
        if (hop_cnt >= 64) {
            double dt = (double)hop_cnt / sr;
            double Lf1 = 10.0*log10(p_fast > 1e-12 ? p_fast : 1e-12) - 1.0;
            double Lf8 = Lf1 - 7.0;
            if (variant == 20) {
                if (Lf8 > -70.0) tau = tau + (dt / 0.64) * (0.064 - tau);
                if (Lf8 >= L_det1) L_det1 = Lf8;
                else if (Lf1 < L_det1) L_det1 += (1.0 - exp(-dt / tau)) * (Lf1 - L_det1);
            } else if (variant == 22) {
                if (Lf8 > -70.0) tau = tau + (dt / 0.64) * (0.064 - tau);
            }
            hop_cnt = 0;
        }
        for (int i = 0; i < n; i++) out_L[pos+i] = (float)L_det1;
        chunk++;
    }
    vDSP_biquad_DestroySetup(setup);
}
