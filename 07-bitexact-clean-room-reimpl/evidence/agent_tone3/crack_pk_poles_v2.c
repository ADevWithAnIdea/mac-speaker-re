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
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    const float  LOG2Ef = 1.4426950408889634f;
    // Test 24 targeted pole hypotheses (mixing f32/f64, PIf/PId, expf/exp2f/exp, Vicanek/Zolzer/s-plane)
    for (int m = 0; m < 24; m++) {
        int ex1=0, ex2=0, ex1_20=0, ex2_20=0, tot=0;
        const char *desc = "";
        int errs1[40], errs2[40];
        for (int i = 0; i < NC; i++) {
            float f0 = C[i].f0, Q = C[i].Q, g = C[i].g;
            float a1 = 0, a2 = 0;
            if (m == 0) {
                desc = "f32: A=sqrtf(powf(10,0.05f*g)), w0=(float)(2*PId*f0/fs), expf, cosf(w0*sqrtf(1-q^2))";
                float A = sqrtf(powf(10.0f, 0.05f*g));
                float w0 = (float)(2.0*PId*(double)f0/48000.0);
                float q = 1.0f / (2.0f*Q*A);
                float sig = w0 * q;
                a2 = expf(-2.0f*sig);
                a1 = -2.0f * expf(-sig) * cosf(w0 * sqrtf(1.0f - q*q));
            } else if (m == 1) {
                desc = "f32: A=sqrtf(powf(10,0.05f*g)), w0=2*PIf*f0/fs, exp2f(-sig*LOG2E), cosf(w0*sqrtf(1-q^2))";
                float A = sqrtf(powf(10.0f, 0.05f*g));
                float w0 = 2.0f*PIf*f0/48000.0f;
                float sig = w0 / (2.0f*Q*A);
                float sw = sig / w0;
                a2 = exp2f(-2.0f*sig*LOG2Ef);
                a1 = -2.0f * exp2f(-sig*LOG2Ef) * cosf(w0 * sqrtf(1.0f - sw*sw));
            } else if (m == 2) {
                desc = "f32: A=sqrtf(powf(10,0.05f*g)), w0=(float)(2*PId*f0/fs), exp2f, cosf(w0*sqrtf(1-sw^2))";
                float A = sqrtf(powf(10.0f, 0.05f*g));
                float w0 = (float)(2.0*PId*(double)f0/48000.0);
                float sig = w0 / (2.0f*Q*A);
                float sw = sig / w0;
                a2 = exp2f(-2.0f*sig*LOG2Ef);
                a1 = -2.0f * exp2f(-sig*LOG2Ef) * cosf(w0 * sqrtf(1.0f - sw*sw));
            } else if (m == 3) {
                desc = "f64 with (double)PIf! A=pow(10,g/40), w0=2*(double)PIf*f0/48000";
                double A = pow(10.0, (double)g/40.0);
                double w0 = 2.0*(double)PIf*(double)f0/48000.0;
                double sig = w0 / (2.0*(double)Q*A);
                a2 = (float)exp(-2.0*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(sqrt(w0*w0 - sig*sig)));
            } else if (m == 4) {
                desc = "f64 with (double)PIf, A=sqrt(pow(10,0.05*g))";
                double A = sqrt(pow(10.0, 0.05*(double)g));
                double w0 = 2.0*(double)PIf*(double)f0/48000.0;
                double sig = w0 / (2.0*(double)Q*A);
                a2 = (float)exp(-2.0*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(sqrt(w0*w0 - sig*sig)));
            } else if (m == 5) {
                desc = "f64 with float w0=2*PIf*f0/fs, float G=powf(10,0.05f*g) -> double poles";
                double A = sqrt((double)powf(10.0f, 0.05f*g));
                double w0 = (double)(2.0f*PIf*f0/48000.0f);
                double sig = w0 / (2.0*(double)Q*A);
                a2 = (float)exp(-2.0*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(sqrt(w0*w0 - sig*sig)));
            } else if (m == 6) {
                desc = "f64 with float w0=(float)(2*PId*f0/fs), float A=sqrtf(powf(10,0.05f*g)) -> double poles";
                double A = (double)sqrtf(powf(10.0f, 0.05f*g));
                double w0 = (double)(float)(2.0*PId*(double)f0/48000.0);
                double sig = w0 / (2.0*(double)Q*A);
                a2 = (float)exp(-2.0*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(sqrt(w0*w0 - sig*sig)));
            } else if (m == 7) {
                desc = "f32: A=powf(10,g/40), w0=2*PIf*f0/fs, r=expf(-sig), a2=expf(-2*sig), a1=-2*r*cosf(sqrtf(w0*w0-sig*sig))";
                float A = powf(10.0f, g/40.0f);
                float w0 = 2.0f*PIf*f0/48000.0f;
                float sig = w0 / (2.0f*Q*A);
                a2 = expf(-2.0f*sig);
                a1 = -2.0f*expf(-sig)*cosf(sqrtf(w0*w0 - sig*sig));
            } else if (m == 8) {
                desc = "f32: A=sqrtf(powf(10,0.05f*g)), w0=2*PIf*f0/fs, double exp/cos of float sig,wd";
                float A = sqrtf(powf(10.0f, 0.05f*g));
                float w0 = 2.0f*PIf*f0/48000.0f;
                float sig = w0 / (2.0f*Q*A);
                float wd = sqrtf(w0*w0 - sig*sig);
                a2 = (float)exp(-2.0*(double)sig);
                a1 = (float)(-2.0*exp(-(double)sig)*cos((double)wd));
            } else if (m == 9) {
                desc = "f32: Vicanek exact: q = 1/(2*Q*A), sig = w0*q, a2=expf(-2*sig), a1=-2*expf(-sig)*cosf(w0*sqrtf(1-q*q)) [PIf]";
                float A = sqrtf(powf(10.0f, 0.05f*g));
                float w0 = 2.0f*PIf*f0/48000.0f;
                float q = 1.0f / (2.0f*Q*A);
                float sig = w0 * q;
                a2 = expf(-2.0f*sig);
                a1 = -2.0f*expf(-sig)*cosf(w0*sqrtf(1.0f - q*q));
            } else if (m == 10) {
                desc = "f32: Vicanek exact with G=powf(10,0.05f*g), q2 = 1/(4*Q*Q*G), sig = w0*sqrtf(q2) [PIf]";
                float G = powf(10.0f, 0.05f*g);
                float w0 = 2.0f*PIf*f0/48000.0f;
                float q2 = 1.0f / (4.0f*Q*Q*G);
                float sig = w0 * sqrtf(q2);
                a2 = expf(-2.0f*sig);
                a1 = -2.0f*expf(-sig)*cosf(w0*sqrtf(1.0f - q2));
            } else if (m == 11) {
                desc = "f32: Vicanek with q2=1/(4*Q*Q*G), G=powf(10,g/20), w0=(float)(2*PId*f0/fs)";
                float G = powf(10.0f, g/20.0f);
                float w0 = (float)(2.0*PId*(double)f0/48000.0);
                float q2 = 1.0f / (4.0f*Q*Q*G);
                float sig = w0 * sqrtf(q2);
                a2 = expf(-2.0f*sig);
                a1 = -2.0f*expf(-sig)*cosf(w0*sqrtf(1.0f - q2));
            } else if (m == 12) {
                desc = "f64: Vicanek with double w0=2*PId*f0/fs, float G=powf(10,0.05f*g)";
                double G = (double)powf(10.0f, 0.05f*g);
                double w0 = 2.0*PId*(double)f0/48000.0;
                double q2 = 1.0 / (4.0*(double)Q*(double)Q*G);
                double sig = w0 * sqrt(q2);
                a2 = (float)exp(-2.0*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(w0*sqrt(1.0 - q2)));
            } else if (m == 13) {
                desc = "f32: expf(-sig) with a2 = expf(-2*sig) and a1 = -2*sqrtf(a2)*cosf(...)";
                float A = sqrtf(powf(10.0f, 0.05f*g));
                float w0 = (float)(2.0*PId*(double)f0/48000.0);
                float sig = w0 / (2.0f*Q*A);
                a2 = expf(-2.0f*sig);
                a1 = -2.0f*sqrtf(a2)*cosf(sqrtf(w0*w0 - sig*sig));
            } else if (m == 14) {
                desc = "f64: s-plane poles p = w0*(-1/(2QA) +- i*sqrt(1-1/(4Q^2A^2))), z = exp(p) with (double)PIf, float Q,g";
                double w0 = 2.0*(double)PIf*(double)f0/48000.0;
                double G = pow(10.0, (double)g/20.0);
                double sig = w0 / (2.0*(double)Q*sqrt(G));
                double wd = sqrt(w0*w0 - sig*sig);
                a2 = (float)exp(-2.0*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(wd));
            } else if (m == 15) {
                desc = "f32: s-plane w0=2*PIf*f0/fs, bw = w0/Q, sig = bw/(2*A), a1 = -2*expf(-sig)*cosf(sqrtf(w0*w0-sig*sig))";
                float A = sqrtf(powf(10.0f, 0.05f*g));
                float w0 = 2.0f*PIf*f0/48000.0f;
                float bw = w0 / Q;
                float sig = bw / (2.0f * A);
                a2 = expf(-2.0f*sig);
                a1 = -2.0f*expf(-sig)*cosf(sqrtf(w0*w0 - sig*sig));
            } else if (m == 16) {
                desc = "f32: w0 = 2*PIf*f0/48000, A = powf(10, g/40), float -> double exp/cos";
                float A = powf(10.0f, g/40.0f);
                float w0 = 2.0f*PIf*f0/48000.0f;
                double sig = (double)w0 / (2.0*(double)Q*(double)A);
                a2 = (float)exp(-2.0*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(sqrt((double)w0*(double)w0 - sig*sig)));
            } else if (m == 17) {
                desc = "f32: w0 = (float)(2*PId*f0/48000), A = expf(g*ln10/40), f32 expf/cosf";
                float A = expf(g * 0.057564627324851146f);
                float w0 = (float)(2.0*PId*(double)f0/48000.0);
                float sig = w0 / (2.0f*Q*A);
                a2 = expf(-2.0f*sig);
                a1 = -2.0f*expf(-sig)*cosf(sqrtf(w0*w0 - sig*sig));
            } else if (m == 18) {
                desc = "f32: w0 = 2*PIf*(f0/48000.0f), G=powf(10,g/20), double sig,exp,cos";
                double G = (double)powf(10.0f, g/20.0f);
                double w0 = (double)(2.0f*PIf*(f0/48000.0f));
                double sig = w0 / (2.0*(double)Q*sqrt(G));
                a2 = (float)exp(-2.0*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(sqrt(w0*w0 - sig*sig)));
            } else if (m == 19) {
                desc = "f64: w0 = 2*PId*f0/fs, G = exp(g*ln10/20), pure f64";
                double G = exp((double)g * 0.11512925464970229);
                double w0 = 2.0*PId*(double)f0/48000.0;
                double sig = w0 / (2.0*(double)Q*sqrt(G));
                a2 = (float)exp(-2.0*sig);
                a1 = (float)(-2.0*exp(-sig)*cos(sqrt(w0*w0 - sig*sig)));
            } else if (m == 20) {
                desc = "f32: w0 = (float)(2*PId*f0/fs), A = (float)pow(10, g/40), f32 sig, expf/cosf(w0*sqrtf(1-q^2))";
                float A = (float)pow(10.0, (double)g/40.0);
                float w0 = (float)(2.0*PId*(double)f0/48000.0);
                float q = 1.0f / (2.0f*Q*A);
                float sig = w0 * q;
                a2 = expf(-2.0f*sig);
                a1 = -2.0f*expf(-sig)*cosf(w0*sqrtf(1.0f - q*q));
            } else if (m == 21) {
                desc = "f32: w0 = 2*PIf*f0/fs, A = (float)pow(10,g/40), a2=(float)exp(-2*sig), a1=(float)(-2*exp(-sig)*cos(wd))";
                float A = (float)pow(10.0, (double)g/40.0);
                float w0 = 2.0f*PIf*f0/48000.0f;
                float sig = w0 / (2.0f*Q*A);
                float wd = w0 * sqrtf(1.0f - (sig/w0)*(sig/w0));
                a2 = (float)exp(-2.0*(double)sig);
                a1 = (float)(-2.0*exp(-(double)sig)*cos((double)wd));
            } else if (m == 22) {
                desc = "f32: Vicanek with q=1/(2*Q*A), a1 = -2*expf(-w0*q)*cosf(w0*sqrtf(1-q*q)) [exp2f]";
                float A = sqrtf(powf(10.0f, 0.05f*g));
                float w0 = (float)(2.0*PId*(double)f0/48000.0);
                float q = 1.0f / (2.0f*Q*A);
                float sig = w0 * q;
                a2 = exp2f(-2.0f*sig*LOG2Ef);
                a1 = -2.0f*exp2f(-sig*LOG2Ef)*cosf(w0*sqrtf(1.0f - q*q));
            } else {
                desc = "f32: 2*PIf*(double)f0/48000.0 cast to float -> f32 Vicanek";
                float A = sqrtf(powf(10.0f, 0.05f*g));
                float w0 = (float)(2.0*(double)PIf*(double)f0/48000.0);
                float q = 1.0f / (2.0f*Q*A);
                float sig = w0 * q;
                a2 = expf(-2.0f*sig);
                a1 = -2.0f*expf(-sig)*cosf(w0*sqrtf(1.0f - q*q));
            }
            int d1 = ulpd(a1, C[i].a1), d2 = ulpd(a2, C[i].a2);
            errs1[i] = d1; errs2[i] = d2;
            if (!d1) { ex1++; if (i<20) ex1_20++; }
            if (!d2) { ex2++; if (i<20) ex2_20++; }
            tot += abs(d1) + abs(d2);
        }
        printf("m=%2d: ex1=%2d/%d(%2d/20) ex2=%2d/%d(%2d/20) tot=%3d | %s\n", m, ex1, NC, ex1_20, ex2, NC, ex2_20, tot, desc);
        if (tot <= 15) {
            printf("      misses: ");
            for (int i = 0; i < NC; i++) if (errs1[i] || errs2[i]) printf("%s(%+d,%+d) ", C[i].nm, errs1[i], errs2[i]);
            printf("\n");
        }
    }
    return 0;
}
