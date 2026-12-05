
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void test_align(int offset_floats) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    float *base_in, *base_out;
    posix_memalign((void**)&base_in, 4096, 4096);
    posix_memalign((void**)&base_out, 4096, 4096);
    memset(base_in, 0, 4096);
    float *xr = base_in + offset_floats;
    float *xi = xr + N2;
    float *Xr = base_out + offset_floats;
    float *Xi = Xr + N2;
    float tmp[640] = {0}; tmp[128] = 1.0f;
    DSPSplitComplex xs = {xr, xi};
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    printf("off=%2d (ptr%%64=%2lu): Xr[1]=%+.9e Xi[1]=%+.9e Xr[7]=%+.9e\n",
           offset_floats, ((size_t)Xr) % 64, Xr[1], Xi[1], Xr[7]);
    fflush(stdout);
    free(base_in); free(base_out);
    vDSP_DFT_DestroySetup(fwd);
}
