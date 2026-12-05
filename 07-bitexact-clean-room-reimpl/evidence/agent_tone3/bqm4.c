
#include <Accelerate/Accelerate.h>
void run_biquadm_4ch(const double *coeffs, size_t n_sec, const float *in4, float *out4, size_t n_frames, size_t bs) {
    // coeffs layout for vDSP_biquadm: [sec0_ch0(5), sec0_ch1(5), ..., sec0_ch3(5), sec1_ch0(5), ...]
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs, (vDSP_Length)n_sec, 4);
    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        const float *ins[4] = { in4 + pos, in4 + n_frames + pos, in4 + 2*n_frames + pos, in4 + 3*n_frames + pos };
        float *outs[4] = { out4 + pos, out4 + n_frames + pos, out4 + 2*n_frames + pos, out4 + 3*n_frames + pos };
        vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)m);
    }
    vDSP_biquadm_DestroySetup(setup);
}
