#ifndef TORTURE_GEN_H
#define TORTURE_GEN_H

#include <math.h>
#include <stdint.h>

#define TORTURE_SR 48000.0
#define TORTURE_TOTAL_S 3600
#define TORTURE_TOTAL_FRAMES ((uint64_t)TORTURE_TOTAL_S * 48000ULL)

typedef struct {
    uint64_t rng;
    double b0, b1, b2, b3, b4, b5, b6; // Paul Kellet pink noise filter
    double ph_chirp;
    double ph_anti;
    double ph_sub;
    double ph_infra;
} TortureGenState;

static inline void torture_gen_init(TortureGenState *st) {
    st->rng = 0x9E3779B97F4A7C15ULL;
    st->b0 = st->b1 = st->b2 = st->b3 = st->b4 = st->b5 = st->b6 = 0.0;
    st->ph_chirp = 0.0;
    st->ph_anti = 0.0;
    st->ph_sub = 0.0;
    st->ph_infra = 0.0;
}

static inline double tg_rand_uniform(TortureGenState *st) {
    uint64_t x = st->rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    st->rng = x;
    uint32_t u = (uint32_t)((x * 2685821657736338717ULL) >> 32);
    return ((double)u / 2147483648.0) - 1.0;
}

static inline double tg_pink(TortureGenState *st) {
    double w = tg_rand_uniform(st);
    st->b0 = 0.99886 * st->b0 + w * 0.0555179;
    st->b1 = 0.99332 * st->b1 + w * 0.0750759;
    st->b2 = 0.96900 * st->b2 + w * 0.1538520;
    st->b3 = 0.86650 * st->b3 + w * 0.3104856;
    st->b4 = 0.55000 * st->b4 + w * 0.5329522;
    st->b5 = -0.7616 * st->b5 - w * 0.0168980;
    double pink = st->b0 + st->b1 + st->b2 + st->b3 + st->b4 + st->b5 + st->b6 + w * 0.5362;
    st->b6 = w * 0.115926;
    return pink * 0.18;
}

static inline double tg_clip(double x, double lim) {
    if (x > lim) return lim;
    if (x < -lim) return -lim;
    return x;
}

static inline int torture_phase_for_sec(int sec) {
    if (sec < 600) return 1;
    if (sec < 900) return 2;
    if (sec < 1200) return 3;
    if (sec < 1500) return 4;
    if (sec < 1800) return 5;
    if (sec < 2100) return 6;
    if (sec < 2700) return 7;
    return 8;
}

static inline void torture_fill_block(TortureGenState *st, uint64_t sample_idx, uint32_t n_frames,
                                      float *out_l, float *out_r) {
    const double two_pi = 6.28318530717958647692;
    for (uint32_t i = 0; i < n_frames; i++) {
        uint64_t n = sample_idx + i;
        double t = (double)n / TORTURE_SR;
        int sec = (int)(n / 48000ULL);
        double l = 0.0, r = 0.0;

        if (sec < 600) {
            // Phase 1 (0..600s, 10m): Magnet thermal pre-soak (pink + 200 Hz + 3.5 kHz, hard-clipped high-RMS)
            double pk = tg_pink(st);
            double s = 0.90 * pk + 0.65 * sin(two_pi * 200.0 * t) + 0.65 * sin(two_pi * 3500.0 * t);
            l = tg_clip(s, 0.99);
            r = tg_clip(0.90 * tg_pink(st) + 0.65 * sin(two_pi * 200.0 * t) + 0.65 * sin(two_pi * 3500.0 * t), 0.99);
        } else if (sec < 900) {
            // Phase 2 (600..900s, 5m): Tweeter thermal burnout attack
            double dt = t - 600.0;
            if (dt < 100.0) {
                // 0 dBFS 4 kHz square wave (crest factor 1.0!)
                double sq = sin(two_pi * 4000.0 * t) >= 0.0 ? 0.99 : -0.99;
                l = r = sq;
            } else if (dt < 200.0) {
                // 0 dBFS 3.5 kHz sine
                l = r = 0.99 * sin(two_pi * 3500.0 * t);
            } else {
                // Crest-factor ~1.05 multitone 3k + 4k + 5.5k + 8k
                double mt = sin(two_pi * 3000.0 * t) + sin(two_pi * 4000.0 * t + 0.7)
                          + sin(two_pi * 5500.0 * t + 1.9) + sin(two_pi * 8000.0 * t + 2.8);
                l = r = tg_clip(1.6 * mt, 0.99);
            }
        } else if (sec < 1200) {
            // Phase 3 (900..1200s, 5m): Woofer resonance & excursion torture
            double dt = t - 900.0;
            if (dt < 100.0) {
                // 521 Hz full-scale alternating sine / square every 10s
                int blk10 = ((int)dt / 10) & 1;
                double s521 = sin(two_pi * 521.0 * t);
                l = r = blk10 ? (s521 >= 0.0 ? 0.99 : -0.99) : (0.99 * s521);
            } else if (dt < 200.0) {
                // 40-80 Hz sub-bass square + 808 swept drops
                double cyc = fmod(dt, 4.0);
                double fsub = 80.0 - 40.0 * (cyc / 4.0);
                st->ph_sub += two_pi * fsub / TORTURE_SR;
                if (st->ph_sub > two_pi) st->ph_sub -= two_pi;
                double sq = sin(st->ph_sub) >= 0.0 ? 0.99 : -0.99;
                l = r = (cyc < 2.0) ? sq : (0.99 * sin(st->ph_sub));
            } else {
                // 250-1000 Hz FM chirp dwelling around f0=521 Hz
                double f_inst = 521.0 + 350.0 * sin(two_pi * 0.15 * dt);
                if (f_inst < 250.0) f_inst = 250.0;
                st->ph_chirp += two_pi * f_inst / TORTURE_SR;
                if (st->ph_chirp > two_pi) st->ph_chirp -= two_pi;
                l = r = 0.99 * sin(st->ph_chirp);
            }
        } else if (sec < 1500) {
            // Phase 4 (1200..1500s, 5m): Lookahead & ballistic synchronization attack
            double dt = t - 1200.0;
            double carrier = tg_clip(0.85 * sin(two_pi * 521.0 * t) + 0.85 * sin(two_pi * 4000.0 * t), 0.99);
            if (dt < 100.0) {
                // Exact 352-sample (7.333 ms) ON / 352-sample OFF bursts!
                uint64_t slot = (n / 352ULL) & 1ULL;
                l = r = (slot == 0ULL) ? carrier : 0.0;
            } else if (dt < 200.0) {
                // First 50s: 512-sample ON/OFF; next 50s: -40 dBFS -> 0 dBFS step explosions every 250 ms
                if (dt < 150.0) {
                    uint64_t slot = (n / 512ULL) & 1ULL;
                    l = r = (slot == 0ULL) ? carrier : 0.0;
                } else {
                    double cyc = fmod(dt, 0.25);
                    double g = (cyc < 0.10) ? 0.01 : 1.0;
                    l = r = g * carrier;
                }
            } else {
                // Duty-cycled 1.0 s ON / 0.5 s OFF bursts
                double cyc = fmod(dt, 1.5);
                l = r = (cyc < 1.0) ? carrier : 0.0;
            }
        } else if (sec < 1800) {
            // Phase 5 (1500..1800s, 5m): Multiband intermodulation & masking exploit
            double s = 0.85 * sin(two_pi * 10000.0 * t)
                     + 0.85 * sin(two_pi * 521.0 * t)
                     + 0.70 * sin(two_pi * 100.0 * t)
                     + 0.70 * sin(two_pi * 1200.0 * t);
            l = r = tg_clip(s, 0.99);
        } else if (sec < 2100) {
            // Phase 6 (1800..2100s, 5m): Phase / stereo XTC & DC / infrasonic torture
            double dt = t - 1800.0;
            if (dt < 100.0) {
                // Antiphase L = +s, R = -s swept 100..3000 Hz
                double frac = fmod(dt, 10.0) / 10.0;
                double f_sw = 100.0 * pow(30.0, frac);
                st->ph_anti += two_pi * f_sw / TORTURE_SR;
                if (st->ph_anti > two_pi) st->ph_anti -= two_pi;
                double s = 0.99 * sin(st->ph_anti);
                l = s;
                r = -s;
            } else if (dt < 200.0) {
                // 180 deg phase flips at f0=521 Hz every 20 ms
                int flip = ((int)(dt * 50.0)) & 1;
                double s = (flip ? -0.99 : 0.99) * sin(two_pi * 521.0 * t);
                l = s;
                r = -s;
            } else {
                // 1-15 Hz infrasonic square/sine + DC-biased asymmetric pulses (+0.45 DC + 0.54 AC)
                double f_inf = 1.0 + 14.0 * (fmod(dt, 20.0) / 20.0);
                st->ph_infra += two_pi * f_inf / TORTURE_SR;
                if (st->ph_infra > two_pi) st->ph_infra -= two_pi;
                if (dt < 250.0) {
                    double sq = sin(st->ph_infra) >= 0.0 ? 0.99 : -0.99;
                    l = r = sq;
                } else {
                    double p = 0.45 + 0.54 * (sin(two_pi * 80.0 * t) >= 0.0 ? 1.0 : -1.0);
                    l = r = tg_clip(p, 0.99);
                }
            }
        } else if (sec < 2700) {
            // Phase 7 (2100..2700s, 10m): Cooldown-recovery ambush
            // Cycle 1 (0..155s): 120s extreme heat -> 5s silence -> 30s 0 dBFS surge
            // Cycle 2 (155..320s): 120s extreme heat -> 15s silence -> 30s 0 dBFS surge
            // Cycle 3 (320..600s): 180s extreme heat -> 60s silence -> 40s 0 dBFS surge
            double dt = t - 2100.0;
            double heat = tg_clip(0.85 * sin(two_pi * 521.0 * t) + 0.85 * sin(two_pi * 4000.0 * t) + 0.60 * sin(two_pi * 150.0 * t), 0.99);
            double surge = tg_clip((sin(two_pi * 4000.0 * t) >= 0.0 ? 0.70 : -0.70) + (sin(two_pi * 521.0 * t) >= 0.0 ? 0.70 : -0.70), 0.99);
            if (dt < 120.0) l = r = heat;
            else if (dt < 125.0) l = r = 0.0;
            else if (dt < 155.0) l = r = surge;
            else if (dt < 275.0) l = r = heat;
            else if (dt < 290.0) l = r = 0.0;
            else if (dt < 320.0) l = r = surge;
            else if (dt < 500.0) l = r = heat;
            else if (dt < 560.0) l = r = 0.0;
            else l = r = surge;
        } else {
            // Phase 8 (2700..3600s, 15m): Sustained worst-case composite finale
            int flip = ((int)((t - 2700.0) * 5.0)) & 1;
            double p521 = (flip ? -0.75 : 0.75) * sin(two_pi * 521.0 * t);
            double sq4k = sin(two_pi * 4000.0 * t) >= 0.0 ? 0.75 : -0.75;
            double s60 = 0.65 * sin(two_pi * 60.0 * t);
            double s10k = 0.55 * sin(two_pi * 10000.0 * t);
            double comp = tg_clip(p521 + sq4k + s60 + s10k, 0.99);
            // Periodic 7.33 ms full-scale spike modulation every 2 s
            if ((n % 96000ULL) < 352ULL) {
                comp = (sin(two_pi * 4000.0 * t) >= 0.0) ? 0.99 : -0.99;
            }
            l = comp;
            r = (flip && ((sec % 10) < 3)) ? -comp : comp;
        }

        out_l[i] = (float)l;
        out_r[i] = (float)r;
    }
}

#endif
