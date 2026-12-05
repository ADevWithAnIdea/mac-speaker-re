#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    /* First: on hf_sym_193, check exact sf computation at blk 157, 158, 186, 187, 188, 189, 190, 191, 192! */
    struct { int b; uint32_t Df_u; uint32_t sf_or; } cases[] = {
        {157, 0xc1f0b168, 0x3f7eba15},
        {158, 0xc21ca74a, 0x3f170ff4},
        {186, 0xc21fe3e6, 0x3f102fe6},
        {187, 0xc21b991a, 0x3f195fd1},
        {188, 0xc217f055, 0x3f21aae6},
        {189, 0xc214747a, 0x3f29fac5},
        {190, 0xc20ffcd0, 0x3f35444b},
        {191, 0xc20c9611, 0x3f3e5c44},
        {192, 0xc209b573, 0x3f466899},
    };
    int nc = 9;
    const char *names[] = {
        "double pow(10,s/20)*(double)(1+1e-6f)",
        "double pow(10,s/20)*(1.0+1e-6)",
        "float  powf(10,s/20)*(1+1e-6f)",
        "float  __exp10f(s/20)*(1+1e-6f)",
        "float  __exp10f(s*0.05f)*(1+1e-6f)",
        "float  expf(s*0.115129255f)*(1+1e-6f)",
        "float  exp2f(s*0.166096405f)*(1+1e-6f)",
        "float  (float)pow(10,s/20)*(1+1e-6f)",
        "float  (float)pow(10,s/20)+1e-6f*S?",
        "double (float)pow(10,(Df+30)/40)*(1+1e-6f)",
        "double (float)(pow(10,(Df+30)/40)*(1+1e-6))",
        "double (float)(pow(10,(Df+30)/40)*(double)(1+1e-6f))",
        "float  powf(10,(Df+30)/40)*(1+1e-6f)",
        "float  expf((Df+30)*ln10/40)*(1+1e-6f)",
    };
    for (int m = 0; m < 14; m++) {
        int ok = 0;
        printf("%-52s: ", names[m]);
        for (int i = 0; i < nc; i++) {
            float Df = u2f(cases[i].Df_u);
            float s_db = 0.5f * (Df + 30.0f);
            float sf = 0;
            switch (m) {
                case 0: sf = (float)(pow(10.0, (double)s_db/20.0) * (double)(1.0f+1e-6f)); break;
                case 1: sf = (float)(pow(10.0, (double)s_db/20.0) * (1.0+1e-6)); break;
                case 2: sf = powf(10.0f, s_db/20.0f) * (1.0f+1e-6f); break;
                case 3: sf = __exp10f(s_db/20.0f) * (1.0f+1e-6f); break;
                case 4: sf = __exp10f(s_db*0.05f) * (1.0f+1e-6f); break;
                case 5: sf = expf(s_db * 0.11512925464970229f) * (1.0f+1e-6f); break;
                case 6: sf = exp2f(s_db * 0.16609640474436812f) * (1.0f+1e-6f); break;
                case 7: sf = (float)pow(10.0, (double)s_db/20.0) * (1.0f+1e-6f); break;
                case 8: sf = (float)pow(10.0, (double)s_db/20.0); sf = fmaf(sf, 1e-6f, sf); break;
                case 9: sf = (float)pow(10.0, ((double)Df+30.0)/40.0) * (1.0f+1e-6f); break;
                case 10: sf = (float)(pow(10.0, ((double)Df+30.0)/40.0) * (1.0+1e-6)); break;
                case 11: sf = (float)(pow(10.0, ((double)Df+30.0)/40.0) * (double)(1.0f+1e-6f)); break;
                case 12: sf = powf(10.0f, (Df+30.0f)/40.0f) * (1.0f+1e-6f); break;
                case 13: sf = expf((Df+30.0f) * 0.05756462732485114f) * (1.0f+1e-6f); break;
            }
            int d = (int)f2u(sf) - (int)cases[i].sf_or;
            if (d == 0) ok++;
            printf("%+d ", d);
        }
        printf(" (%d/9)\n", ok);
    }
    return 0;
}
