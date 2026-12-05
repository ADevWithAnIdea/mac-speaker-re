#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>

static uint64_t f64_bits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static uint32_t f32_bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

typedef double (*fn1d)(double);
typedef double (*fn2d)(double, double);
typedef float  (*fn1f)(float);
typedef float  (*fn2f)(float, float);

static uint64_t rng_state = 0x123456789abcdef0ULL;
static double rand_range(double lo, double hi) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    double u = (double)(rng_state >> 11) * (1.0 / 9007199254740992.0);
    return lo + u * (hi - lo);
}

static void test_1d(void *h, const char *name, fn1d apple, double lo, double hi, int N) {
    fn1d dar = (fn1d)dlsym(h, name);
    if (!dar) { printf("%-10s: MISSING\n", name); return; }
    int diffs = 0; uint64_t max_ulp = 0;
    for (int i = 0; i < N; i++) {
        double x = rand_range(lo, hi);
        uint64_t a = f64_bits(apple(x)), b = f64_bits(dar(x));
        if (a != b) {
            diffs++;
            uint64_t u = a > b ? a - b : b - a;
            if (u > max_ulp) max_ulp = u;
        }
    }
    printf("%-10s (f64, [%g, %g]): %6d/%d diffs (%.2f%%), max_ulp=%llu\n",
           name, lo, hi, diffs, N, 100.0 * diffs / N, (unsigned long long)max_ulp);
}

static void test_1f(void *h, const char *name, fn1f apple, double lo, double hi, int N) {
    fn1f dar = (fn1f)dlsym(h, name);
    if (!dar) { printf("%-10s: MISSING\n", name); return; }
    int diffs = 0; uint32_t max_ulp = 0;
    for (int i = 0; i < N; i++) {
        float x = (float)rand_range(lo, hi);
        uint32_t a = f32_bits(apple(x)), b = f32_bits(dar(x));
        if (a != b) {
            diffs++;
            uint32_t u = a > b ? a - b : b - a;
            if (u > max_ulp) max_ulp = u;
        }
    }
    printf("%-10s (f32, [%g, %g]): %6d/%d diffs (%.2f%%), max_ulp=%u\n",
           name, lo, hi, diffs, N, 100.0 * diffs / N, max_ulp);
}

extern double __exp10(double);
extern float __exp10f(float);

int main(void) {
    void *h = dlopen("./libdarling_m.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    const int N = 100000;
    test_1d(h, "exp", exp, -20.0, 20.0, N);
    test_1d(h, "exp2", exp2, -20.0, 20.0, N);
    test_1d(h, "__exp10", __exp10, -5.0, 2.0, N);
    test_1d(h, "log", log, 1e-12, 100.0, N);
    test_1d(h, "log10", log10, 1e-12, 100.0, N);
    test_1d(h, "log2", log2, 1e-12, 100.0, N);
    test_1d(h, "sin", sin, -3.14159265, 3.14159265, N);
    test_1d(h, "cos", cos, -3.14159265, 3.14159265, N);
    test_1d(h, "tan", tan, 0.0001, 1.56, N);
    test_1d(h, "tanh", tanh, -5.0, 5.0, N);
    test_1d(h, "sinh", sinh, -5.0, 5.0, N);
    test_1d(h, "cosh", cosh, -5.0, 5.0, N);
    // pow(10, x)
    {
        fn2d dar = (fn2d)dlsym(h, "pow");
        int diffs = 0; uint64_t max_ulp = 0;
        for (int i = 0; i < N; i++) {
            double x = rand_range(-5.0, 2.0);
            uint64_t a = f64_bits(pow(10.0, x)), b = f64_bits(dar(10.0, x));
            if (a != b) { diffs++; uint64_t u = a > b ? a - b : b - a; if (u > max_ulp) max_ulp = u; }
        }
        printf("%-10s (f64, 10^[-5, 2]): %6d/%d diffs (%.2f%%), max_ulp=%llu\n",
               "pow(10,x)", diffs, N, 100.0 * diffs / N, (unsigned long long)max_ulp);
    }
    printf("--- float32 ---\n");
    test_1f(h, "expf", expf, -20.0, 20.0, N);
    test_1f(h, "exp2f", exp2f, -20.0, 20.0, N);
    test_1f(h, "__exp10f", __exp10f, -5.0, 2.0, N);
    test_1f(h, "logf", logf, 1e-12, 100.0, N);
    test_1f(h, "log10f", log10f, 1e-12, 100.0, N);
    test_1f(h, "log2f", log2f, 1e-12, 100.0, N);
    test_1f(h, "sinf", sinf, -3.14159265, 3.14159265, N);
    test_1f(h, "cosf", cosf, -3.14159265, 3.14159265, N);
    test_1f(h, "tanf", tanf, 0.0001, 1.56, N);
    test_1f(h, "tanhf", tanhf, -5.0, 5.0, N);
    {
        fn2f dar = (fn2f)dlsym(h, "powf");
        int diffs = 0; uint32_t max_ulp = 0;
        for (int i = 0; i < N; i++) {
            float x = (float)rand_range(-5.0, 2.0);
            uint32_t a = f32_bits(powf(10.0f, x)), b = f32_bits(dar(10.0f, x));
            if (a != b) { diffs++; uint32_t u = a > b ? a - b : b - a; if (u > max_ulp) max_ulp = u; }
        }
        printf("%-10s (f32, 10^[-5, 2]): %6d/%d diffs (%.2f%%), max_ulp=%u\n",
               "powf(10,x)", diffs, N, 100.0 * diffs / N, max_ulp);
    }
    return 0;
}
