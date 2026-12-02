#include "torture_gen.h"
#include "physics_eval.h"

void ffi_torture_gen_init(TortureGenState *st) { torture_gen_init(st); }
void ffi_torture_fill_block(TortureGenState *st, uint64_t sample_idx, uint32_t n_frames, float *out_l, float *out_r) {
    torture_fill_block(st, sample_idx, n_frames, out_l, out_r);
}
void ffi_init_aid37_drivers(DriverPhysics drv[4]) { init_aid37_drivers(drv); }
void ffi_driver_physics_step_block(DriverPhysics *d, const float *in_pcm, const float *out_pcm, uint32_t n) {
    driver_physics_step_block(d, in_pcm, out_pcm, n);
}
void ffi_driver_physics_flush_sec(DriverPhysics *d, DriverSecStats *out) {
    *out = driver_physics_flush_sec(d);
}
int ffi_torture_phase_for_sec(int sec) { return torture_phase_for_sec(sec); }
