"""Step 90: Fingerprint the EXACT ramp generator producing the 10 observed block-boundary hex values!"""
import ctypes
import subprocess
from pathlib import Path

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

void fingerprint(void) {
    const uint32_t target[10] = {
        0x00000000, 0x3dda740f, 0x3e5a7409, 0x3ea3d705, 0x3eda7405,
        0x3f088883, 0x3f23d703, 0x3f3f2583, 0x3f5a7403, 0x3f75c283
    };
    const float step = 1.0f / 4800.0f;
    float ones[513], out[513], out2[513];
    for (int i = 0; i < 513; i++) ones[i] = 1.0f;

    /* 1. vDSP_vramp(0, step, 4801) single-shot */
    {
        float r[4801]; float z = 0.0f;
        vDSP_vramp(&z, &step, r, 1, 4801);
        int ok = 0;
        for (int b = 0; b < 10; b++) if (f2u(r[b*512]) == target[b]) ok++;
        printf("1. single-shot vramp(4801):  %2d/10 | r[33]=0x%08x r[512]=0x%08x r[1024]=0x%08x r[4608]=0x%08x\n",
               ok, f2u(r[33]), f2u(r[512]), f2u(r[1024]), f2u(r[4608]));
    }
    /* 2. chained vDSP_vramp(513) su = r[512] */
    {
        float su = 0.0f; int ok = 0; uint32_t r33 = 0, b1 = 0, b2 = 0, b9 = 0;
        for (int b = 0; b < 10; b++) {
            if (f2u(su) == target[b]) ok++;
            if (b == 1) b1 = f2u(su); if (b == 2) b2 = f2u(su); if (b == 9) b9 = f2u(su);
            vDSP_vramp(&su, &step, out, 1, 513);
            if (b == 0) r33 = f2u(out[33]);
            su = out[512];
        }
        printf("2. chained vramp(513):       %2d/10 | r[33]=0x%08x r[512]=0x%08x r[1024]=0x%08x r[4608]=0x%08x\n",
               ok, r33, b1, b2, b9);
    }
    /* 3. vDSP_vrampmul(ones, &su, &step, 512) */
    {
        float su = 0.0f; int ok = 0; uint32_t r33 = 0, b1 = 0, b2 = 0, b9 = 0;
        for (int b = 0; b < 10; b++) {
            if (f2u(su) == target[b]) ok++;
            if (b == 1) b1 = f2u(su); if (b == 2) b2 = f2u(su); if (b == 9) b9 = f2u(su);
            vDSP_vrampmul(ones, 1, &su, &step, out, 1, 512);
            if (b == 0) r33 = f2u(out[33]);
        }
        printf("3. vrampmul(512):            %2d/10 | r[33]=0x%08x r[512]=0x%08x r[1024]=0x%08x r[4608]=0x%08x\n",
               ok, r33, b1, b2, b9);
    }
    /* 4. vDSP_vrampmul2(ones, &su, &step, 512) */
    {
        float su = 0.0f; int ok = 0; uint32_t r33 = 0, b1 = 0, b2 = 0, b9 = 0;
        for (int b = 0; b < 10; b++) {
            if (f2u(su) == target[b]) ok++;
            if (b == 1) b1 = f2u(su); if (b == 2) b2 = f2u(su); if (b == 9) b9 = f2u(su);
            vDSP_vrampmul2(ones, ones, 1, &su, &step, out, out2, 1, 512);
            if (b == 0) r33 = f2u(out[33]);
        }
        printf("4. vrampmul2(512):           %2d/10 | r[33]=0x%08x r[512]=0x%08x r[1024]=0x%08x r[4608]=0x%08x\n",
               ok, r33, b1, b2, b9);
    }
    /* 5. scalar g += step */
    {
        float g = 0.0f; int ok = 0; uint32_t r33 = 0, b1 = 0, b2 = 0, b9 = 0;
        for (int i = 0; i <= 4608; i++) {
            if (i == 33) r33 = f2u(g);
            if (i % 512 == 0) {
                int b = i / 512;
                if (f2u(g) == target[b]) ok++;
                if (b == 1) b1 = f2u(g); if (b == 2) b2 = f2u(g); if (b == 9) b9 = f2u(g);
            }
            g += step;
        }
        printf("5. scalar g += step:         %2d/10 | r[33]=0x%08x r[512]=0x%08x r[1024]=0x%08x r[4608]=0x%08x\n",
               ok, r33, b1, b2, b9);
    }
    /* 6. Compare out[0..511] of vramp(513) vs vrampmul(512) vs vrampmul2(512)! */
    {
        float rA[513], rB[512], rC[512], suA=0, suB=0, suC=0;
        vDSP_vramp(&suA, &step, rA, 1, 513);
        vDSP_vrampmul(ones, 1, &suB, &step, rB, 1, 512);
        vDSP_vrampmul2(ones, ones, 1, &suC, &step, rC, out2, 1, 512);
        int dAB=0, dAC=0, dBC=0;
        for (int i = 0; i < 512; i++) {
            if (f2u(rA[i]) != f2u(rB[i])) dAB++;
            if (f2u(rA[i]) != f2u(rC[i])) dAC++;
            if (f2u(rB[i]) != f2u(rC[i])) dBC++;
        }
        printf("6. Diffs in blk0 [0..511]: vramp vs vrampmul=%d, vramp vs vrampmul2=%d, vrampmul vs vrampmul2=%d\n", dAB, dAC, dBC);
        printf("   End state after 512: vramp[512]=0x%08x, vrampmul_su=0x%08x, vrampmul2_su=0x%08x\n",
               f2u(rA[512]), f2u(suB), f2u(suC));
    }
}
"""

(SCRATCH / "step90.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step90.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep90.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep90.dylib"))
lib.fingerprint()
