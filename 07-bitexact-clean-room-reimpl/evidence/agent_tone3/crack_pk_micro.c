#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int ulpd(float a, float b) {
    uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
    int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    return sa - sb;
}
typedef struct { float f0, Q, g, b0, b1, b2, a1, a2; const char *nm; } PKCase;
static const PKCase C[] = {
  { (float)(278.93319702148438), (float)(2.2000000476837158), (float)(1.8999999761581421), (float)(1.0018537044525146), (float)(-1.9839270114898682), (float)(0.98339658975601196), (float)(-1.9839098453521729), (float)(0.98523306846618652), "s0" },
  { (float)(1124.0723876953125), (float)(1.9751181602478027), (float)(4.4577560424804688), (float)(1.01957106590271), (float)(-1.923816442489624), (float)(0.92524558305740356), (float)(-1.9229929447174072), (float)(0.9439932107925415), "s1" },
  { (float)(1788), (float)(2), (float)(5), (float)(1.0344500541687012), (float)(-1.8660500049591064), (float)(0.8838050365447998), (float)(-1.8637794256210327), (float)(0.91598445177078247), "s3" },
  { (float)(991.2008056640625), (float)(3), (float)(3.2192158699035645), (float)(1.0081864595413208), (float)(-1.9483904838562012), (float)(0.95671653747558594), (float)(-1.9481920003890991), (float)(0.96470451354980469), "s4" },
  { (float)(6000.00390625), (float)(3), (float)(3), (float)(1.0442330837249756), (float)(-1.2827202081680298), (float)(0.76426643133163452), (float)(-1.276517391204834), (float)(0.80229663848876953), "s9" },
  { (float)(12368.2119140625), (float)(3), (float)(4.190000057220459), (float)(1.1219003200531006), (float)(0.020396888256072998), (float)(0.56753748655319214), (float)(0.055416233837604523), (float)(0.6544184684753418), "s11" },
  { (float)(2307.24560546875), (float)(3), (float)(1.7200000286102295), (float)(1.0100212097167969), (float)(-1.8268826007843018), (float)(0.90338045358657837), (float)(-1.8263320922851562), (float)(0.91285115480422974), "s13" },
  { (float)(3000), (float)(2.4561924934387207), (float)(2), (float)(1.018317699432373), (float)(-1.7268784046173096), (float)(0.85045284032821655), (float)(-1.7253003120422363), (float)(0.86719250679016113), "s14" },
  { (float)(3978.03466796875), (float)(3), (float)(3.7699627876281738), (float)(1.0377755165100098), (float)(-1.625802755355835), (float)(0.83542561531066895), (float)(-1.6222093105316162), (float)(0.86960774660110474), "s15" },
  { (float)(918.4442138671875), (float)(2), (float)(4.5659008026123047), (float)(1.0162103176116943), (float)(-1.9412792921066284), (float)(0.93917685747146606), (float)(-1.940725564956665), (float)(0.9548335075378418), "s17" },
  { (float)(7698.33984375), (float)(1.3999999761581421), (float)(4.31573486328125), (float)(1.1663987636566162), (float)(-0.9136275053024292), (float)(0.46102416515350342), (float)(-0.85658353567123413), (float)(0.57037901878356934), "s18" },
  { (float)(202), (float)(1.2000000476837158), (float)(3.0999999046325684), (float)(1.0040261745452881), (float)(-1.9810926914215088), (float)(0.97775918245315552), (float)(-1.9810426235198975), (float)(0.98173534870147705), "s19" },
  { (float)(555), (float)(2.5), (float)(6), (float)(1.0104188919067383), (float)(-1.9745936393737793), (float)(0.96939635276794434), (float)(-1.9744157791137695), (float)(0.97963744401931763), "s20" },
  { (float)(874.596923828125), (float)(2), (float)(0.90184986591339111), (float)(1.0030113458633423), (float)(-1.9344555139541626), (float)(0.9441872239112854), (float)(-1.9343609809875488), (float)(0.94710403680801392), "s21" },
  { (float)(2306.484130859375), (float)(7.880000114440918), (float)(4.874906063079834), (float)(1.0110559463500977), (float)(-1.8825516700744629), (float)(0.96066349744796753), (float)(-1.8823075294494629), (float)(0.97147530317306519), "s22" },
  { (float)(1167.4461669921875), (float)(4), (float)(2), (float)(1.0044797658920288), (float)(-1.9437024593353271), (float)(0.96213841438293457), (float)(-1.9436075687408447), (float)(0.96652328968048096), "s25" },
  { (float)(8945.30859375), (float)(5.0783615112304688), (float)(1.392558217048645), (float)(1.0176997184753418), (float)(-0.71024715900421143), (float)(0.79285389184951782), (float)(-0.70800149440765381), (float)(0.80830800533294678), "s26" },
  { (float)(5500), (float)(4), (float)(2.5), (float)(1.0255873203277588), (float)(-1.3986014127731323), (float)(0.83259731531143188), (float)(-1.3960937261581421), (float)(0.85567694902420044), "s27" },
  { (float)(950), (float)(3), (float)(3.5), (float)(1.008543848991394), (float)(-1.9516937732696533), (float)(0.95833539962768555), (float)(-1.9514946937561035), (float)(0.96668016910552979), "s28" },
  { (float)(360), (float)(1), (float)(2), (float)(1.0055181980133057), (float)(-1.9568402767181396), (float)(0.95349627733230591), (float)(-1.9566962718963623), (float)(0.958870530128479), "s29" },
  { (float)(8000), (float)(1), (float)(12.041199826559248), (float)(1.7995288372039795), (float)(-1.2065913677215576), (float)(0.18588624894618988), (float)(-0.8135610818862915), (float)(0.59238481521606445), "c0" },
  { (float)(8000), (float)(2), (float)(12.041199826559248), (float)(1.4064537286758423), (float)(-1.01466965675354), (float)(0.48812472820281982), (float)(-0.88975656032562256), (float)(0.7696654200553894), "c1" },
  { (float)(8000), (float)(1), (float)(6), (float)(1.3342452049255371), (float)(-0.92200320959091187), (float)(0.29454684257507324), (float)(-0.76967704296112061), (float)(0.47646591067314148), "c2" },
  { (float)(16000), (float)(1), (float)(12.041199826559248), (float)(2.1737709045410156), (float)(-0.24708263576030731), (float)(-0.052880551666021347), (float)(0.52288806438446045), (float)(0.35091978311538696), "c3" },
  { (float)(16000), (float)(2), (float)(12.041199826559248), (float)(1.726331353187561), (float)(0.38119903206825256), (float)(0.2325185090303421), (float)(0.74766409397125244), (float)(0.59238481521606445), "c4" },
  { (float)(12000), (float)(1), (float)(12.041199826559248), (float)(2.078237771987915), (float)(-0.71537739038467407), (float)(0.025745609775185585), (float)(-0.067332223057746887), (float)(0.45593813061714172), "c5" },
  { (float)(12000), (float)(2), (float)(6), (float)(1.2545857429504395), (float)(-0.1360204815864563), (float)(0.41736796498298645), (float)(-0.037554126232862473), (float)(0.57348740100860596), "c6" },
  { (float)(6000), (float)(1), (float)(12.041199826559248), (float)(1.6135218143463135), (float)(-1.4415323734283447), (float)(0.31252998113632202), (float)(-1.1907124519348145), (float)(0.67523193359375), "c7" },
  { (float)(4000), (float)(1), (float)(12.041199826559248), (float)(1.4113243818283081), (float)(-1.6581363677978516), (float)(0.4825635552406311), (float)(-1.5339138507843018), (float)(0.7696654200553894), "c8" },
  { (float)(1000), (float)(0.5), (float)(6), (float)(1.0924102067947388), (float)(-1.8284547328948975), (float)(0.75166279077529907), (float)(-1.8152036666870117), (float)(0.8308219313621521), "c9" },
  { (float)(1000), (float)(1), (float)(6), (float)(1.0466196537017822), (float)(-1.8986326456069946), (float)(0.86835432052612305), (float)(-1.8951530456542969), (float)(0.91149431467056274), "c10" },
  { (float)(1000), (float)(2), (float)(12), (float)(1.0499794483184814), (float)(-1.9531357288360596), (float)(0.91998893022537231), (float)(-1.9508968591690063), (float)(0.96772956848144531), "c11" },
};
static const int NC = 32;

int main(void) {
    const float  PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float  s32 = 0.8660254037844386f;
    const float  s32_lo = 0.8660253882408142f; // sqrtf(3)/2

    // Sweep A_mode (0..11) x H_mode (0..19) x w0_mode (0..3) x hsq_mode (0..1: double h*h vs float h*h)
    int best20 = 999999, best32 = 999999;
    for (int am = 0; am < 12; am++)
    for (int hm = 0; hm < 20; hm++)
    for (int wm = 0; wm < 4; wm++)
    for (int hsq = 0; hsq < 2; hsq++) {
        int tot20=0, tot32=0, ex0=0, ex1=0, ex2=0, ex0_20=0, ex1_20=0, ex2_20=0, max20=0;
        for (int i = 0; i < NC; i++) {
            float f0 = C[i].f0, Q = C[i].Q, g = C[i].g;
            float a1 = C[i].a1, a2 = C[i].a2;
            float G = powf(10.0f, 0.05f*g), A = sqrtf(G);
            float w0 = (wm==0) ? ((2.0f*PIf*f0)/48000.0f)
                     : (wm==1) ? (2.0f*PIf*(f0/48000.0f))
                     : (wm==2) ? (f0*(2.0f*PIf/48000.0f))
                     : (float)(2.0*PId*(double)f0/48000.0);
            float w1 = (hm >= 10) ? (float)(PId/3.0) : (PIf/3.0f);
            float w2 = (hm >= 10) ? (float)(2.0*PId/3.0) : (2.0f*PIf/3.0f);
            int hh = hm % 10;
            float h1=0, h2=0;
            if (hh == 0) {
                float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                float n1 = w0*w1*A/Q, k1 = w0*w1/(Q*A);
                float n2 = w0*w2*A/Q, k2 = w0*w2/(Q*A);
                h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hh == 1) {
                float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                float n1 = (w0*A/Q)*w1, k1 = (w0/(Q*A))*w1;
                float n2 = (w0*A/Q)*w2, k2 = (w0/(Q*A))*w2;
                h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hh == 2) {
                float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                float n1 = (w0/Q)*A*w1, k1 = (w0/Q)/A*w1;
                float n2 = (w0/Q)*A*w2, k2 = (w0/Q)/A*w2;
                h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hh == 3) {
                float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                float b1 = w0*w1/Q, b2 = w0*w2/Q;
                float n1 = b1*A, k1 = b1/A, n2 = b2*A, k2 = b2/A;
                h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hh == 4) {
                float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                float b1 = (w0/Q)*w1, b2 = (w0/Q)*w2;
                float n1 = b1*A, k1 = b1/A, n2 = b2*A, k2 = b2/A;
                h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hh == 5) {
                // Using f0, f1=8000, f2=16000!
                float f1=8000.0f, f2=16000.0f;
                float d1 = f0*f0 - f1*f1, d2 = f0*f0 - f2*f2;
                float n1 = f0*f1*A/Q, k1 = f0*f1/(Q*A);
                float n2 = f0*f2*A/Q, k2 = f0*f2/(Q*A);
                h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hh == 6) {
                // Using f0, f1=8000, f2=16000 with b = f0/Q!
                float f1=8000.0f, f2=16000.0f;
                float d1 = f0*f0 - f1*f1, d2 = f0*f0 - f2*f2;
                float bw = f0/Q;
                float n1 = bw*A*f1, k1 = (bw/A)*f1;
                float n2 = bw*A*f2, k2 = (bw/A)*f2;
                h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else if (hh == 7) {
                // Using w0*w0 = w02, d = w1*w1 - w02, (w0/Q*w1)^2 * G
                float w02 = w0*w0;
                float d1 = w1*w1 - w02, d2 = w2*w2 - w02;
                float t1 = w0*w1/Q, t2 = w0*w2/Q;
                float t12 = t1*t1, t22 = t2*t2;
                h1 = sqrtf((d1*d1 + G*t12)/(d1*d1 + t12/G));
                h2 = sqrtf((d2*d2 + G*t22)/(d2*d2 + t22/G));
            } else if (hh == 8) {
                // Using Qp = Q*A, Qz = Q/A, n1 = w0*w1/Qz, k1 = w0*w1/Qp
                float d1 = w0*w0 - w1*w1, d2 = w0*w0 - w2*w2;
                float Qp = Q*A, Qz = Q/A;
                float n1 = (w0/Qz)*w1, k1 = (w0/Qp)*w1;
                float n2 = (w0/Qz)*w2, k2 = (w0/Qp)*w2;
                h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            } else {
                // Using A = powf(10, g/40), d1 = (w0-w1)*(w0+w1)
                float A2 = powf(10.0f, g/40.0f);
                float d1 = (w0-w1)*(w0+w1), d2 = (w0-w2)*(w0+w2);
                float n1 = w0*w1*A2/Q, k1 = w0*w1/(Q*A2);
                float n2 = w0*w2*A2/Q, k2 = w0*w2/(Q*A2);
                h1 = sqrtf((d1*d1 + n1*n1)/(d1*d1 + k1*k1));
                h2 = sqrtf((d2*d2 + n2*n2)/(d2*d2 + k2*k2));
            }

            float A1f=0, A2f=0;
            if (am == 0) {
                float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32*(a1 + a2);
                float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32*(a1 - a2);
                A1f = r1*r1 + i1*i1; A2f = r2*r2 + i2*i2;
            } else if (am == 1) {
                float r1 = 1.0f + 0.5f*(a1 - a2), i1 = s32*(a1 + a2);
                float r2 = 1.0f - 0.5f*(a1 + a2), i2 = s32*(a1 - a2);
                A1f = r1*r1 + i1*i1; A2f = r2*r2 + i2*i2;
            } else if (am == 2) {
                float r1 = (1.0f - 0.5f*a2) + 0.5f*a1, i1 = s32*(a1 + a2);
                float r2 = (1.0f - 0.5f*a2) - 0.5f*a1, i2 = s32*(a1 - a2);
                A1f = r1*r1 + i1*i1; A2f = r2*r2 + i2*i2;
            } else if (am == 3) {
                // a2*z^-2 + a1*z^-1 + 1 using Horner in complex float32 at z^-1 = (0.5, -s32)!
                float cr1 = 0.5f, ci1 = -s32;
                float t1r = a2*cr1 + a1, t1i = a2*ci1;
                float r1 = t1r*cr1 - t1i*ci1 + 1.0f, i1 = t1r*ci1 + t1i*cr1;
                float cr2 = -0.5f, ci2 = -s32;
                float t2r = a2*cr2 + a1, t2i = a2*ci2;
                float r2 = t2r*cr2 - t2i*ci2 + 1.0f, i2 = t2r*ci2 + t2i*cr2;
                A1f = r1*r1 + i1*i1; A2f = r2*r2 + i2*i2;
            } else if (am == 4) {
                // Horner with z = (0.5, +s32): z^2 + a1*z + a2
                float cr1 = 0.5f, ci1 = s32;
                float t1r = cr1 + a1, t1i = ci1;
                float r1 = t1r*cr1 - t1i*ci1 + a2, i1 = t1r*ci1 + t1i*cr1;
                float cr2 = -0.5f, ci2 = s32;
                float t2r = cr2 + a1, t2i = ci2;
                float r2 = t2r*cr2 - t2i*ci2 + a2, i2 = t2r*ci2 + t2i*cr2;
                A1f = r1*r1 + i1*i1; A2f = r2*r2 + i2*i2;
            } else if (am == 5) {
                // Explicit cosf(w), sinf(w), cosf(2w), sinf(2w) with w1=PIf/3, w2=2*PIf/3
                float c1 = cosf(PIf/3.0f), s1 = sinf(PIf/3.0f);
                float c2 = cosf(2.0f*PIf/3.0f), s2 = sinf(2.0f*PIf/3.0f);
                float r1 = 1.0f + a1*c1 + a2*c2, i1 = -a1*s1 - a2*s2;
                float c1b = cosf(2.0f*PIf/3.0f), s1b = sinf(2.0f*PIf/3.0f);
                float c2b = cosf(4.0f*PIf/3.0f), s2b = sinf(4.0f*PIf/3.0f);
                float r2 = 1.0f + a1*c1b + a2*c2b, i2 = -a1*s1b - a2*s2b;
                A1f = r1*r1 + i1*i1; A2f = r2*r2 + i2*i2;
            } else if (am == 6) {
                // Using z = exp(jw): r1 = (cos(2w) + a1*cos(w) + a2), i1 = (sin(2w) + a1*sin(w))
                float r1 = -0.5f + 0.5f*a1 + a2, i1 = s32 + s32*a1;
                float r2 = -0.5f - 0.5f*a1 + a2, i2 = -s32 + s32*a1;
                A1f = r1*r1 + i1*i1; A2f = r2*r2 + i2*i2;
            } else if (am == 7) {
                // Using z = exp(jw) factored: i1 = s32*(1 + a1), i2 = s32*(a1 - 1)
                float r1 = a2 + 0.5f*(a1 - 1.0f), i1 = s32*(1.0f + a1);
                float r2 = a2 - 0.5f*(a1 + 1.0f), i2 = s32*(a1 - 1.0f);
                A1f = r1*r1 + i1*i1; A2f = r2*r2 + i2*i2;
            } else if (am == 8) {
                // Using s32_lo = 0.86602538824f!
                float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, i1 = s32_lo*(a1 + a2);
                float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, i2 = s32_lo*(a1 - a2);
                A1f = r1*r1 + i1*i1; A2f = r2*r2 + i2*i2;
            } else if (am == 9) {
                // Using 0.75f * (a1 + a2)^2 instead of (s32*(a1+a2))^2!!
                float r1 = 1.0f + 0.5f*a1 - 0.5f*a2, t1 = a1 + a2;
                float r2 = 1.0f - 0.5f*a1 - 0.5f*a2, t2 = a1 - a2;
                A1f = r1*r1 + 0.75f*(t1*t1); A2f = r2*r2 + 0.75f*(t2*t2);
            } else if (am == 10) {
                // Using 0.75f * (1 + a1)^2 for z^2+a1*z+a2!
                float r1 = -0.5f + 0.5f*a1 + a2, t1 = 1.0f + a1;
                float r2 = -0.5f - 0.5f*a1 + a2, t2 = a1 - 1.0f;
                A1f = r1*r1 + 0.75f*(t1*t1); A2f = r2*r2 + 0.75f*(t2*t2);
            } else {
                // Using A1 = (1 + a1 + a2)^2 ... NO: r1 = (1 + a1*0.5f) - a2*0.5f, i1 = -a1*s32 - a2*s32
                float r1 = 1.0f + a1*0.5f - a2*0.5f, i1 = -a1*s32 - a2*s32;
                float r2 = 1.0f - a1*0.5f - a2*0.5f, i2 = -a1*s32 + a2*s32;
                A1f = r1*r1 + i1*i1; A2f = r2*r2 + i2*i2;
            }

            double s0 = 1.0 + a1 + a2;
            double M0 = s0*s0;
            double M1 = hsq ? ((double)A1f * (double)(h1*h1)) : ((double)A1f * ((double)h1*(double)h1));
            double M2 = hsq ? ((double)A2f * (double)(h2*h2)) : ((double)A2f * ((double)h2*(double)h2));
            double B1 = M0 - 2.0*M1 + 2.0*M2;
            double B2 = 2.0*M1 - (4.0/3.0)*M0 - (2.0/3.0)*M2;
            double sB1 = sqrt(B1);
            double W = 0.5*(s0 + sB1);
            float b1 = (float)(0.5*(s0 - sB1));
            double b0d = 0.5*(W + sqrt(W*W + B2));
            float b0 = (float)b0d, b2 = (float)(W - b0d);

            int e0 = abs(ulpd(b0, C[i].b0)), e1 = abs(ulpd(b1, C[i].b1)), e2 = abs(ulpd(b2, C[i].b2));
            if (!e0) { ex0++; if (i<20) ex0_20++; }
            if (!e1) { ex1++; if (i<20) ex1_20++; }
            if (!e2) { ex2++; if (i<20) ex2_20++; }
            tot32 += e0 + e1 + e2;
            if (i < 20) {
                tot20 += e0 + e1 + e2;
                int mx = e0 > e1 ? (e0 > e2 ? e0 : e2) : (e1 > e2 ? e1 : e2);
                if (mx > max20) max20 = mx;
            }
        }
        if (tot20 < best20 || tot32 < best32 || tot20 <= 120) {
            if (tot20 < best20) best20 = tot20;
            if (tot32 < best32) best32 = tot32;
            printf("am=%2d hm=%2d wm=%d hsq=%d: tot20=%3d(max=%2d) ex20=(%2d,%2d,%2d) | tot32=%3d ex32=(%2d,%2d,%2d)\n",
                   am, hm, wm, hsq, tot20, max20, ex0_20, ex1_20, ex2_20, tot32, ex0, ex1, ex2);
        }
    }
    return 0;
}
