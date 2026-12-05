#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float f0, Q, g, b0, b1, b2, a1, a2; const char *nm; } PKCase;
static const PKCase C[20] = {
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
};

int main(void) {
    const float PIf = 3.14159265358979323846f;
    const double PId = 3.14159265358979323846;
    const float s32 = 0.8660254037844386f;

    // Precompute exact oracle M1, M2 and double M1_d, M2_d!
    double M1_ora[20], M2_ora[20], M1_d[20], M2_d[20];
    for (int i = 0; i < 20; i++) {
        double b0=C[i].b0, b1=C[i].b1, b2=C[i].b2, a1=C[i].a1, a2=C[i].a2;
        double br1=b0+0.5*b1-0.5*b2, bi1=sqrt(0.75)*(b1+b2);
        double br2=b0-0.5*b1-0.5*b2, bi2=sqrt(0.75)*(b1-b2);
        M1_ora[i] = br1*br1 + bi1*bi1; M2_ora[i] = br2*br2 + bi2*bi2;
        double ar1=1+0.5*a1-0.5*a2, ai1=sqrt(0.75)*(a1+a2);
        double ar2=1-0.5*a1-0.5*a2, ai2=sqrt(0.75)*(a1-a2);
        double G=pow(10.0, (double)C[i].g/20.0), w0=2*PId*C[i].f0/48000.0;
        double w1=PId/3.0, w2=2*PId/3.0;
        double d1=w0*w0-w1*w1, n1=w0*w1/C[i].Q;
        double d2=w0*w0-w2*w2, n2=w0*w2/C[i].Q;
        M1_d[i] = (ar1*ar1+ai1*ai1) * (d1*d1+G*n1*n1)/(d1*d1+n1*n1/G);
        M2_d[i] = (ar2*ar2+ai2*ai2) * (d2*d2+G*n2*n2)/(d2*d2+n2*n2/G);
    }

    // Test 12 completely distinct ways to compute |H_ana(w)|^2 or |H_ana(w)| in float32!
    for (int m = 0; m < 12; m++) {
        double sse1 = 0, sse2 = 0, dot1 = 0, nx1 = 0, ny1 = 0;
        const char *desc = "";
        for (int i = 0; i < 20; i++) {
            float f0=C[i].f0, Q=C[i].Q, g=C[i].g, a1=C[i].a1, a2=C[i].a2;
            float G = powf(10.0f, 0.05f*g), A = sqrtf(G);
            float w0 = 2.0f*PIf*f0/48000.0f, w1 = PIf/3.0f, w2 = 2.0f*PIf/3.0f;
            float r1 = 1.0f+0.5f*a1-0.5f*a2, i1 = s32*(a1+a2);
            float r2 = 1.0f-0.5f*a1-0.5f*a2, i2 = s32*(a1-a2);
            float A1f = r1*r1+i1*i1, A2f = r2*r2+i2*i2;
            double H1=0, H2=0;
            if (m == 0) {
                desc = "base_h2: sqrtf((d^2+n^2)/(d^2+k^2))^2";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float n1=w0*w1*A/Q, k1=w0*w1/(Q*A), n2=w0*w2*A/Q, k2=w0*w2/(Q*A);
                float h1=sqrtf((d1*d1+n1*n1)/(d1*d1+k1*k1)), h2=sqrtf((d2*d2+n2*n2)/(d2*d2+k2*k2));
                H1=(double)h1*h1; H2=(double)h2*h2;
            } else if (m == 1) {
                desc = "f32 H2=(d^2+n^2)/(d^2+k^2) NO sqrt";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float n1=w0*w1*A/Q, k1=w0*w1/(Q*A), n2=w0*w2*A/Q, k2=w0*w2/(Q*A);
                H1=(d1*d1+n1*n1)/(d1*d1+k1*k1); H2=(d2*d2+n2*n2)/(d2*d2+k2*k2);
            } else if (m == 2) {
                desc = "f32 complex division |(d + j*n)/(d + j*k)| = sqrtf(re^2+im^2)";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float n1=w0*w1*A/Q, k1=w0*w1/(Q*A), n2=w0*w2*A/Q, k2=w0*w2/(Q*A);
                float den1=d1*d1+k1*k1, re1=(d1*d1+n1*k1)/den1, im1=(n1*d1-d1*k1)/den1;
                float den2=d2*d2+k2*k2, re2=(d2*d2+n2*k2)/den2, im2=(n2*d2-d2*k2)/den2;
                H1 = (double)(re1*re1+im1*im1); H2 = (double)(re2*re2+im2*im2);
            } else if (m == 3) {
                desc = "f32 complex division -> sqrtf(re^2+im^2)^2";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float n1=w0*w1*A/Q, k1=w0*w1/(Q*A), n2=w0*w2*A/Q, k2=w0*w2/(Q*A);
                float den1=d1*d1+k1*k1, re1=(d1*d1+n1*k1)/den1, im1=(n1*d1-d1*k1)/den1;
                float den2=d2*d2+k2*k2, re2=(d2*d2+n2*k2)/den2, im2=(n2*d2-d2*k2)/den2;
                float h1=sqrtf(re1*re1+im1*im1), h2=sqrtf(re2*re2+im2*im2);
                H1=(double)h1*h1; H2=(double)h2*h2;
            } else if (m == 4) {
                desc = "f32 parallel BP: H(s) = 1 + (G-1)*(s*w0/(Q*A)) / (s^2+s*w0/(Q*A)+w0^2)";
                // Wait: for AlgVer=1: (s^2 + s*w0*A/Q + w0^2)/(s^2 + s*w0/(Q*A) + w0^2) = 1 + (A - 1/A)*(s*w0/Q)/(...)
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float k1=w0*w1/(Q*A), k2=w0*w2/(Q*A);
                float b1=w0*w1*(A - 1.0f/A)/Q, b2=w0*w2*(A - 1.0f/A)/Q;
                float den1=d1*d1+k1*k1, re1=1.0f + (b1*k1)/den1, im1=(b1*d1)/den1;
                float den2=d2*d2+k2*k2, re2=1.0f + (b2*k2)/den2, im2=(b2*d2)/den2;
                H1=(double)(re1*re1+im1*im1); H2=(double)(re2*re2+im2*im2);
            } else if (m == 5) {
                desc = "f32 H2 = 1 + (G^2 - 1) * k1^2 / (d1^2 + k1^2) -> sqrtf";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float k1=w0*w1/(Q*A), k2=w0*w2/(Q*A);
                float h1=sqrtf(1.0f + (G*G - 1.0f)*(k1*k1)/(d1*d1 + k1*k1));
                float h2=sqrtf(1.0f + (G*G - 1.0f)*(k2*k2)/(d2*d2 + k2*k2));
                H1=(double)h1*h1; H2=(double)h2*h2;
            } else if (m == 6) {
                desc = "f32 H2 = 1 + (G^2 - 1) * k1^2 / (d1^2 + k1^2) NO sqrt";
                float d1=w0*w0-w1*w1, d2=w0*w0-w2*w2;
                float k1=w0*w1/(Q*A), k2=w0*w2/(Q*A);
                H1=(double)(1.0f + (G*G - 1.0f)*(k1*k1)/(d1*d1 + k1*k1));
                H2=(double)(1.0f + (G*G - 1.0f)*(k2*k2)/(d2*d2 + k2*k2));
            } else if (m == 7) {
                desc = "f32 Vicanek: R1 = (1-f1^2)^2 + (f1/Q)^2*G ... with normalized u=w/w0 -> NO sqrt";
                float u1=w1/w0, u2=w2/w0;
                float d1=1.0f-u1*u1, d2=1.0f-u2*u2;
                float n1=u1*A/Q, k1=u1/(Q*A), n2=u2*A/Q, k2=u2/(Q*A);
                H1=(double)((d1*d1+n1*n1)/(d1*d1+k1*k1));
                H2=(double)((d2*d2+n2*n2)/(d2*d2+k2*k2));
            } else if (m == 8) {
                desc = "f32 Vicanek normalized u=w/w0 -> WITH sqrtf";
                float u1=w1/w0, u2=w2/w0;
                float d1=1.0f-u1*u1, d2=1.0f-u2*u2;
                float n1=u1*A/Q, k1=u1/(Q*A), n2=u2*A/Q, k2=u2/(Q*A);
                float h1=sqrtf((d1*d1+n1*n1)/(d1*d1+k1*k1)), h2=sqrtf((d2*d2+n2*n2)/(d2*d2+k2*k2));
                H1=(double)h1*h1; H2=(double)h2*h2;
            } else if (m == 9) {
                desc = "f32 f0_rad = 2*PIf*f0 (analog rad/s!), w1=2*PIf*8000, w2=2*PIf*16000 -> sqrtf";
                float wa0=2.0f*PIf*f0, wa1=2.0f*PIf*8000.0f, wa2=2.0f*PIf*16000.0f;
                float d1=wa0*wa0-wa1*wa1, d2=wa0*wa0-wa2*wa2;
                float n1=wa0*wa1*A/Q, k1=wa0*wa1/(Q*A), n2=wa0*wa2*A/Q, k2=wa0*wa2/(Q*A);
                float h1=sqrtf((d1*d1+n1*n1)/(d1*d1+k1*k1)), h2=sqrtf((d2*d2+n2*n2)/(d2*d2+k2*k2));
                H1=(double)h1*h1; H2=(double)h2*h2;
            } else if (m == 10) {
                desc = "f32 f0_rad = 2*PIf*f0 (analog rad/s!) NO sqrt";
                float wa0=2.0f*PIf*f0, wa1=2.0f*PIf*8000.0f, wa2=2.0f*PIf*16000.0f;
                float d1=wa0*wa0-wa1*wa1, d2=wa0*wa0-wa2*wa2;
                float n1=wa0*wa1*A/Q, k1=wa0*wa1/(Q*A), n2=wa0*wa2*A/Q, k2=wa0*wa2/(Q*A);
                H1=(double)((d1*d1+n1*n1)/(d1*d1+k1*k1));
                H2=(double)((d2*d2+n2*n2)/(d2*d2+k2*k2));
            } else {
                desc = "double H2 exact";
                double Gd=pow(10.0,(double)g/20.0), wd=2*PId*f0/48000.0;
                double d1=wd*wd-(PId/3)*(PId/3), n1=wd*(PId/3)/Q;
                double d2=wd*wd-(2*PId/3)*(2*PId/3), n2=wd*(2*PId/3)/Q;
                H1=(d1*d1+Gd*n1*n1)/(d1*d1+n1*n1/Gd);
                H2=(d2*d2+Gd*n2*n2)/(d2*d2+n2*n2/Gd);
            }
            double M1c = (double)A1f * H1, M2c = (double)A2f * H2;
            double e1 = (M1c - M1_ora[i])/M1_ora[i], e2 = (M2c - M2_ora[i])/M2_ora[i];
            sse1 += e1*e1; sse2 += e2*e2;
            double x = (M1c - M1_d[i])/M1_d[i], y = (M1_ora[i] - M1_d[i])/M1_d[i];
            dot1 += x*y; nx1 += x*x; ny1 += y*y;
        }
        double r1 = (nx1>0 && ny1>0) ? dot1/sqrt(nx1*ny1) : 0;
        printf("m=%2d: rms_M1=%.2e rms_M2=%.2e cos(dM1)=%+.3f | %s\n", m, sqrt(sse1/20), sqrt(sse2/20), r1, desc);
    }
    return 0;
}
