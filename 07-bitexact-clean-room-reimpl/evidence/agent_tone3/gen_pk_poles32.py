import json, os

sc = '/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_tone3'
pk20 = json.load(open(f'{sc}/all20_peaking_exact.json'))
cl14 = json.load(open(f'{sc}/clean_pk_cases.json'))

cases = []
for k in sorted(pk20.keys(), key=int):
    e = pk20[k]
    c = e['boost']
    cases.append((e['f0'], e['Q'], abs(e['g']), c[0], c[1], c[2], c[3], c[4], f"s{k}"))
for i, e in enumerate(cl14[:12]):
    c = e['c']
    cases.append((e['f0'], e['Q'], abs(e['g']), c[0], c[1], c[2], c[3], c[4], f"c{i}"))

rows = ",\n".join(
    f'    {{ (float)({f0:.17g}), (float)({Q:.17g}), (float)({g:.17g}), (float)({b0:.17g}), (float)({b1:.17g}), (float)({b2:.17g}), (float)({a1:.17g}), (float)({a2:.17g}), "{nm}" }}'
    for f0, Q, g, b0, b1, b2, a1, a2, nm in cases
)

c_src = f'''#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {{
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}}

typedef struct {{ float f0, Q, g, b0, b1, b2, a1, a2; const char *name; }} Case;
static const Case CASES[32] = {{
{rows}
}};

int main(void) {{
    const float PIf = 3.14159265358979323846f, fs_f = 48000.0f;
    const double PId = 3.14159265358979323846, fs_d = 48000.0;

    // 1. Test ALL pure-float32 and mixed-double pole formulas across ALL 32 cases!
    // gm: how A is computed (0: sqrtf(powf(10, 0.05f*g)), 1: powf(10, 0.025f*g), 2: sqrtf(powf(10, g/20.0f)),
    //     3: powf(10, g/40.0f), 4: (float)pow(10.0, g/40.0), 5: (float)sqrt(pow(10.0, g/20.0)),
    //     6: expf(g * 0.0575646273f), 7: exp2f(g * 0.0830482024f))
    // wm: how w0 is computed (0: 2*PIf*f0/fs, 1: 2*PIf*(f0/fs), 2: f0*(2*PIf/fs), 3: (float)(2*PId*f0/fs_d))
    // sm: how sig is computed (0: w0/(2*Q*A), 1: (w0/(2*Q))/A, 2: (0.5f*w0)/(Q*A), 3: (w0*0.5f/Q)/A)
    // rm: how a2 & a1 are computed:
    //     0: r=expf(-sig); a2=expf(-2*sig); a1=-2*r*cosf(sqrtf(w0*w0-sig*sig))
    //     1: r=expf(-sig); a2=r*r;          a1=-2*r*cosf(sqrtf(w0*w0-sig*sig))
    //     2: r=expf(-sig); a2=r*r;          a1=-2*r*cosf(w0*sqrtf(1-1/(4*Q*Q*A*A)))
    //     3: double poles from f32 inputs: w0d=2*PId*f0/fs_d, Ad=pow(10.0, g/40.0), ...
    //     4: double poles from f32 A, w0, sig!
    //     5: r=expf(-sig); a2=expf(-2*sig); a1=-2*r*cosf(w0*sqrtf(1-(sig/w0)*(sig/w0)))
    //     6: r=(float)exp(-sig); a2=(float)exp(-2.0*sig); a1=(float)(-2.0*exp(-sig)*cos(sqrt((double)w0*w0-(double)sig*sig)))
    int best_tot = 99999;
    for (int gm = 0; gm < 8; gm++)
    for (int wm = 0; wm < 4; wm++)
    for (int sm = 0; sm < 4; sm++)
    for (int rm = 0; rm < 7; rm++) {{
        int ex1=0, ex2=0, tot=0, ex1_20=0, ex2_20=0;
        for (int i = 0; i < 32; i++) {{
            float f0 = CASES[i].f0, Q = CASES[i].Q, g = CASES[i].g;
            float A = 1.0f;
            if (gm==0) A = sqrtf(powf(10.0f, 0.05f * g));
            else if (gm==1) A = powf(10.0f, 0.025f * g);
            else if (gm==2) A = sqrtf(powf(10.0f, g / 20.0f));
            else if (gm==3) A = powf(10.0f, g / 40.0f);
            else if (gm==4) A = (float)pow(10.0, (double)g / 40.0);
            else if (gm==5) A = (float)sqrt(pow(10.0, (double)g / 20.0));
            else if (gm==6) A = expf(g * 0.057564627324851146f);
            else A = exp2f(g * 0.08304820237218406f);

            float w0 = (wm==0) ? ((2.0f*PIf*f0)/fs_f)
                     : (wm==1) ? (2.0f*PIf*(f0/fs_f))
                     : (wm==2) ? (f0*(2.0f*PIf/fs_f))
                     : (float)(2.0*PId*(double)f0/fs_d);

            float sig = (sm==0) ? (w0 / (2.0f * Q * A))
                      : (sm==1) ? ((w0 / (2.0f * Q)) / A)
                      : (sm==2) ? ((0.5f * w0) / (Q * A))
                      : ((w0 * 0.5f / Q) / A);

            float a1 = 0, a2 = 0;
            if (rm == 0) {{
                float r = expf(-sig);
                a2 = expf(-2.0f * sig);
                a1 = -2.0f * r * cosf(sqrtf(w0*w0 - sig*sig));
            }} else if (rm == 1) {{
                float r = expf(-sig);
                a2 = r * r;
                a1 = -2.0f * r * cosf(sqrtf(w0*w0 - sig*sig));
            }} else if (rm == 2) {{
                float r = expf(-sig);
                a2 = r * r;
                float q = 1.0f / (2.0f * Q * A);
                a1 = -2.0f * r * cosf(w0 * sqrtf(1.0f - q*q));
            }} else if (rm == 3) {{
                double Ad = pow(10.0, (double)g / 40.0);
                double w0d = 2.0 * PId * (double)f0 / fs_d;
                double sigd = w0d / (2.0 * (double)Q * Ad);
                double rd = exp(-sigd);
                a2 = (float)(rd * rd);
                a1 = (float)(-2.0 * rd * cos(sqrt(w0d*w0d - sigd*sigd)));
            }} else if (rm == 4) {{
                double rd = exp(-(double)sig);
                a2 = (float)(rd * rd);
                a1 = (float)(-2.0 * rd * cos(sqrt((double)w0*w0 - (double)sig*sig)));
            }} else if (rm == 5) {{
                float r = expf(-sig);
                a2 = expf(-2.0f * sig);
                float sw = sig / w0;
                a1 = -2.0f * r * cosf(w0 * sqrtf(1.0f - sw*sw));
            }} else {{
                double sigd = (double)sig, w0d = (double)w0;
                a2 = (float)exp(-2.0 * sigd);
                a1 = (float)(-2.0 * exp(-sigd) * cos(sqrt(w0d*w0d - sigd*sigd)));
            }}
            int d1 = abs(ulpd(a1, CASES[i].a1)), d2 = abs(ulpd(a2, CASES[i].a2));
            if (!d1) {{ ex1++; if (i < 20) ex1_20++; }}
            if (!d2) {{ ex2++; if (i < 20) ex2_20++; }}
            tot += d1 + d2;
        }}
        if (tot < best_tot || tot <= 10) {{
            if (tot < best_tot) best_tot = tot;
            printf("gm=%d wm=%d sm=%d rm=%d: ex1=%2d/32(%2d/20) ex2=%2d/32(%2d/20) tot=%2d\\n",
                   gm, wm, sm, rm, ex1, ex1_20, ex2, ex2_20, tot);
        }}
    }}
    return 0;
}}
'''
open(f'{sc}/crack_pk_poles32.c', 'w').write(c_src)
os.system(f'clang -O2 -ffp-contract=off -o {sc}/crack_pk_poles32_nf {sc}/crack_pk_poles32.c -lm')
os.system(f'clang -O2 -ffp-contract=on  -o {sc}/crack_pk_poles32_fm {sc}/crack_pk_poles32.c -lm')
print("=== NO FMA ===")
os.system(f'{sc}/crack_pk_poles32_nf')
print("=== FMA ON ===")
os.system(f'{sc}/crack_pk_poles32_fm')
