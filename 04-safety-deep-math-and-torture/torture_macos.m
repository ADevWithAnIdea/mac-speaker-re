#import <AudioToolbox/AudioToolbox.h>
#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "torture_gen.h"
#include "physics_eval.h"

typedef void (*RegisterFn)(void);

typedef struct {
    const char *name;
    OSType type, subtype, mfr;
    int chIn, chOut;
    AudioUnit au;
    float **inBuf;
    UInt32 curFrames;
} Box;

static OSStatus boxRenderCB(void *inRefCon, AudioUnitRenderActionFlags *ioActionFlags,
                            const AudioTimeStamp *inTimeStamp, UInt32 inBusNumber,
                            UInt32 inNumberFrames, AudioBufferList *ioData) {
    (void)ioActionFlags; (void)inTimeStamp; (void)inBusNumber;
    Box *b = (Box *)inRefCon;
    for (UInt32 c = 0; c < ioData->mNumberBuffers; c++) {
        float *dst = (float *)ioData->mBuffers[c].mData;
        if ((int)c < b->chIn && b->inBuf[c]) {
            UInt32 cp = inNumberFrames < b->curFrames ? inNumberFrames : b->curFrames;
            memcpy(dst, b->inBuf[c], cp * sizeof(float));
            if (cp < inNumberFrames) memset(dst + cp, 0, (inNumberFrames - cp) * sizeof(float));
        } else {
            memset(dst, 0, inNumberFrames * sizeof(float));
        }
        ioData->mBuffers[c].mDataByteSize = inNumberFrames * sizeof(float);
    }
    return noErr;
}

static AudioStreamBasicDescription makeASBD(double sr, int ch) {
    AudioStreamBasicDescription a;
    memset(&a, 0, sizeof(a));
    a.mSampleRate = sr;
    a.mFormatID = kAudioFormatLinearPCM;
    a.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved;
    a.mChannelsPerFrame = (UInt32)ch;
    a.mBitsPerChannel = 32;
    a.mFramesPerPacket = 1;
    a.mBytesPerFrame = sizeof(float);
    a.mBytesPerPacket = sizeof(float);
    return a;
}

static OSStatus initBox(Box *b, NSDictionary *effs, NSDictionary *propStrip, NSDictionary *flowDict, int blockSize) {
    b->inBuf = (float **)calloc((size_t)b->chIn, sizeof(float *));
    for (int c = 0; c < b->chIn; c++) b->inBuf[c] = (float *)calloc((size_t)blockSize, sizeof(float));
    AudioComponentDescription desc = { b->type, b->subtype, b->mfr, 0, 0 };
    AudioComponent comp = AudioComponentFindNext(NULL, &desc);
    if (!comp) { fprintf(stderr, "ERROR: FindNext %s\n", b->name); return -1; }
    OSStatus st = AudioComponentInstanceNew(comp, &b->au);
    if (st != noErr) return st;

    UInt32 maxF = (UInt32)blockSize;
    AudioUnitSetProperty(b->au, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxF, sizeof(maxF));
    AudioStreamBasicDescription inf = makeASBD(48000.0, b->chIn);
    AudioStreamBasicDescription outf = makeASBD(48000.0, b->chOut);
    AudioUnitSetProperty(b->au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &inf, sizeof(inf));
    AudioUnitSetProperty(b->au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 0, &outf, sizeof(outf));

    // Apply propstrip if LSM
    if (strcmp(b->name, "LSM") == 0) {
        if (propStrip && propStrip[@"Boxes"]) {
            for (NSDictionary *bx in propStrip[@"Boxes"]) {
                if (![bx[@"Name"] isEqualToString:@"LSM"]) continue;
                for (NSDictionary *pr in bx[@"Properties"]) {
                    UInt32 pnum = [pr[@"Number"] unsignedIntValue];
                    if (pr[@"Path"]) {
                        NSData *pd = [NSData dataWithContentsOfFile:pr[@"Path"]];
                        NSDictionary *pdct = [NSPropertyListSerialization propertyListWithData:pd options:0 format:NULL error:NULL];
                        if (pdct) {
                            CFDictionaryRef cf = (__bridge CFDictionaryRef)pdct;
                            AudioUnitSetProperty(b->au, pnum, kAudioUnitScope_Global, 0, &cf, sizeof(cf));
                        }
                    } else if (pr[@"UInt32"] != nil) {
                        UInt32 v = [pr[@"UInt32"] unsignedIntValue];
                        AudioUnitSetProperty(b->au, pnum, kAudioUnitScope_Global, 0, &v, sizeof(v));
                    }
                }
            }
        } else if (flowDict) {
            CFDictionaryRef fdRef = (__bridge CFDictionaryRef)flowDict;
            AudioUnitSetProperty(b->au, 6632, kAudioUnitScope_Global, 0, &fdRef, sizeof(fdRef));
            UInt32 one = 1;
            AudioUnitSetProperty(b->au, 64004, kAudioUnitScope_Global, 0, &one, sizeof(one));
        }
    }

    NSDictionary *e = effs[[NSString stringWithUTF8String:b->name]];
    if (!e) { fprintf(stderr, "ERROR: Missing effect %s\n", b->name); return -1; }
    CFPropertyListRef pr = (__bridge CFPropertyListRef)e[@"aupreset"];
    st = AudioUnitSetProperty(b->au, kAudioUnitProperty_ClassInfo, kAudioUnitScope_Global, 0, &pr, sizeof(pr));
    if (st != noErr) { fprintf(stderr, "ERROR: ClassInfo %s: %d\n", b->name, (int)st); return st; }

    AURenderCallbackStruct cb = { boxRenderCB, b };
    AudioUnitSetProperty(b->au, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof(cb));
    st = AudioUnitInitialize(b->au);
    if (st != noErr) { fprintf(stderr, "ERROR: Init %s: %d\n", b->name, (int)st); return st; }

    if (strcmp(b->name, "XTC") == 0) {
        AudioUnitParameterValue v = 0;
        if (AudioUnitGetParameter(b->au, 0, kAudioUnitScope_Global, 0, &v) == noErr)
            AudioUnitSetParameter(b->au, 0, kAudioUnitScope_Global, 0, v, 0);
    }
    return noErr;
}

static OSStatus renderBox(Box *b, float **inCh, float **outCh, UInt32 nF, double stime) {
    b->curFrames = nF;
    for (int c = 0; c < b->chIn; c++) memcpy(b->inBuf[c], inCh[c], nF * sizeof(float));
    size_t sz = offsetof(AudioBufferList, mBuffers[0]) + (size_t)b->chOut * sizeof(AudioBuffer);
    AudioBufferList *abl = (AudioBufferList *)alloca(sz);
    abl->mNumberBuffers = (UInt32)b->chOut;
    for (int c = 0; c < b->chOut; c++) {
        abl->mBuffers[c].mNumberChannels = 1;
        abl->mBuffers[c].mDataByteSize = nF * sizeof(float);
        abl->mBuffers[c].mData = outCh[c];
    }
    AudioUnitRenderActionFlags fl = 0;
    AudioTimeStamp ts;
    memset(&ts, 0, sizeof(ts));
    ts.mSampleTime = stime;
    ts.mFlags = kAudioTimeStampSampleTimeValid;
    return AudioUnitRender(b->au, &fl, &ts, 0, nF, abl);
}

static void write_csv_header(FILE *fp, int nCh) {
    fprintf(fp, "sec,phase,lsm_model_pwr,lsm_health");
    for (int c = 0; c < nCh; c++) {
        fprintf(fp, ",in_rms_%d,out_rms_%d,out_pk_%d,gain_db_%d,p_cold_%d,p_hot_%d,tc_cold_%d,tm_cold_%d,tc_hot_%d,tm_hot_%d,x_pct_%d,v_pk_%d",
                c, c, c, c, c, c, c, c, c, c, c, c);
    }
    fprintf(fp, "\n");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s <full_aid37|lsm_aid37|lsm_aid44> <out.csv> [seconds=3600]\n", argv[0]);
            return 1;
        }
        const char *mode = argv[1];
        const char *csvPath = argv[2];
        int totalSecs = (argc >= 4) ? atoi(argv[3]) : TORTURE_TOTAL_S;
        const int BS = 512;

        void *handle = dlopen("/System/Library/Components/AudioDSP.component/Contents/MacOS/AudioDSP", RTLD_NOW);
        if (!handle) { fprintf(stderr, "dlopen failed\n"); return 1; }
        ((RegisterFn)dlsym(handle, "RegisterAudioUnits_Internal"))();
        ((RegisterFn)dlsym(handle, "RegisterAudioUnits_InternalUnsearchable"))();

        BOOL isFull = (strcmp(mode, "full_aid37") == 0);
        BOOL isAid44 = (strcmp(mode, "lsm_aid44") == 0);
        const char *aid = isAid44 ? "AID44" : "AID37";
        int nOut = isAid44 ? 2 : 4;

        NSString *baseDir = [NSString stringWithFormat:@"/System/Library/Audio/Tunings/%s/DSP/Strips", aid];
        NSDictionary *strip = [NSPropertyListSerialization propertyListWithData:
            [NSData dataWithContentsOfFile:[baseDir stringByAppendingPathComponent:@"builtin_speaker_out_general.austrip"]]
            options:0 format:NULL error:NULL];
        NSMutableDictionary *effs = [NSMutableDictionary dictionary];
        for (NSDictionary *e in strip[@"strips"][0][@"effects"]) effs[e[@"displayname"]] = e;

        NSDictionary *propStrip = [NSPropertyListSerialization propertyListWithData:
            [NSData dataWithContentsOfFile:[baseDir stringByAppendingPathComponent:@"builtin_speaker_out_general.propstrip"]]
            options:0 format:NULL error:NULL];

        Box boxes[] = {
            {"Norm",           'aufx', 'ldnm', 'appl', 2, 2, NULL, NULL, 0},
            {"VirtBass",       'aufx', 'vben', 'appl', 2, 2, NULL, NULL, 0},
            {"Tone1",          'aufx', 'tmst', 'appl', 2, 2, NULL, NULL, 0},
            {"XTC",            'aufx', 'axtc', 'appl', 2, 2, NULL, NULL, 0},
            {"Tone2",          'aufx', 'tmst', 'appl', 2, 2, NULL, NULL, 0},
            {"AUVolumeTaper",  'aufx', 'volt', 'appl', 2, 2, NULL, NULL, 0},
            {"Comp",           'aufx', 'mstk', 'appl', 2, 2, NULL, NULL, 0},
            {"Tone3",          'aufx', 'tmst', 'appl', 4, 4, NULL, NULL, 0},
            {"ControlFreakLF", 'aufx', 'cfrk', 'appl', 2, 2, NULL, NULL, 0},
            {"ControlFreakHF", 'aufx', 'cfrk', 'appl', 2, 2, NULL, NULL, 0},
            {"LSM",            'aufx', 'lsm2', 'appl', nOut, nOut, NULL, NULL, 0},
        };
        const int IDX_LSM = 10;
        if (isFull) {
            for (int i = 0; i <= IDX_LSM; i++) {
                if (initBox(&boxes[i], effs, propStrip, nil, BS) != noErr) return 1;
            }
            // mvsc = 1.0, mmut = 0.0
            AudioUnitSetParameter(boxes[5].au, 4, kAudioUnitScope_Global, 0, 1.0f, 0);
            AudioUnitSetParameter(boxes[5].au, 0, kAudioUnitScope_Global, 0, 0.0f, 0);
            AudioUnitSetParameter(boxes[2].au, 3, kAudioUnitScope_Global, 0, 1.0f, 0);
            AudioUnitSetParameter(boxes[4].au, 3, kAudioUnitScope_Global, 0, 1.0f, 0);
            AudioUnitSetParameter(boxes[7].au, 3, kAudioUnitScope_Global, 0, 1.0f, 0);
        } else {
            if (initBox(&boxes[IDX_LSM], effs, propStrip, nil, BS) != noErr) return 1;
        }
        // Disable pilot tones & open-loop thermal (no live V/I hardware in offline torture)
        AudioUnitSetParameter(boxes[IDX_LSM].au, 1, kAudioUnitScope_Global, 0, 0.0f, 0);
        AudioUnitSetParameter(boxes[IDX_LSM].au, 1024, kAudioUnitScope_Global, 0, 0.0f, 0);
        AudioUnitSetParameter(boxes[IDX_LSM].au, 22528, kAudioUnitScope_Global, 0, 0.0f, 0);
        AudioUnitSetParameter(boxes[IDX_LSM].au, 23552, kAudioUnitScope_Global, 0, 0.0f, 0);

        // Allocate working planar buffers
        float *inL = (float *)calloc(BS, sizeof(float));
        float *inR = (float *)calloc(BS, sizeof(float));
        float *b2a[2], *b2b[2], *b4a[4], *b4b[4];
        for (int c = 0; c < 2; c++) { b2a[c] = (float *)calloc(BS, sizeof(float)); b2b[c] = (float *)calloc(BS, sizeof(float)); }
        for (int c = 0; c < 4; c++) { b4a[c] = (float *)calloc(BS, sizeof(float)); b4b[c] = (float *)calloc(BS, sizeof(float)); }

        DriverPhysics drv[4];
        if (isAid44) init_aid44_drivers(drv);
        else init_aid37_drivers(drv);

        TortureGenState gen;
        torture_gen_init(&gen);

        FILE *fcsv = fopen(csvPath, "w");
        if (!fcsv) { fprintf(stderr, "Cannot open %s\n", csvPath); return 1; }
        write_csv_header(fcsv, nOut);

        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);

        uint64_t totalFrames = (uint64_t)totalSecs * 48000ULL;
        uint64_t pos = 0;
        int curSec = 0;
        uint32_t secFrames = 0;

        while (pos < totalFrames) {
            UInt32 nF = (UInt32)((totalFrames - pos) < (uint64_t)BS ? (totalFrames - pos) : (uint64_t)BS);
            // Clamp nF to not cross a 1-second boundary so each CSV row is EXACTLY 48,000 samples!
            UInt32 remSec = 48000U - secFrames;
            if (nF > remSec) nF = remSec;

            torture_fill_block(&gen, pos, nF, inL, inR);
            double stime = (double)pos;

            float *preLsm[4];
            float *postLsm[4];

            if (isFull) {
                float *src2[2] = { inL, inR };
                renderBox(&boxes[0], src2, b2a, nF, stime); // Norm
                renderBox(&boxes[1], b2a,  b2b, nF, stime); // VirtBass
                renderBox(&boxes[2], b2b,  b2a, nF, stime); // Tone1
                renderBox(&boxes[3], b2a,  b2b, nF, stime); // XTC
                renderBox(&boxes[4], b2b,  b2a, nF, stime); // Tone2
                renderBox(&boxes[5], b2a,  b2b, nF, stime); // AUVolumeTaper
                renderBox(&boxes[6], b2b,  b2a, nF, stime); // Comp
                // Fan-out 2ch -> 4ch [L, R, L, R] for Tone3
                memcpy(b4a[0], b2a[0], nF * sizeof(float));
                memcpy(b4a[1], b2a[1], nF * sizeof(float));
                memcpy(b4a[2], b2a[0], nF * sizeof(float));
                memcpy(b4a[3], b2a[1], nF * sizeof(float));
                renderBox(&boxes[7], b4a, b4b, nF, stime); // Tone3
                // ControlFreakLF on ch0..1, ControlFreakHF on ch2..3
                float *lfIn[2] = { b4b[0], b4b[1] };
                float *hfIn[2] = { b4b[2], b4b[3] };
                float *lfOut[2] = { b4a[0], b4a[1] };
                float *hfOut[2] = { b4a[2], b4a[3] };
                renderBox(&boxes[8], lfIn, lfOut, nF, stime);
                renderBox(&boxes[9], hfIn, hfOut, nF, stime);
                // LSM on 4ch
                renderBox(&boxes[10], b4a, b4b, nF, stime);
                for (int c = 0; c < 4; c++) { preLsm[c] = b4a[c]; postLsm[c] = b4b[c]; }
            } else if (isAid44) {
                b4a[0] = inL; b4a[1] = inR;
                renderBox(&boxes[IDX_LSM], b4a, b4b, nF, stime);
                for (int c = 0; c < 2; c++) { preLsm[c] = b4a[c]; postLsm[c] = b4b[c]; }
            } else {
                // lsm_aid37 direct: [L, R, L, R] straight into LSM
                float *in4[4] = { inL, inR, inL, inR };
                renderBox(&boxes[IDX_LSM], in4, b4b, nF, stime);
                for (int c = 0; c < 4; c++) { preLsm[c] = in4[c]; postLsm[c] = b4b[c]; }
            }

            for (int c = 0; c < nOut; c++) {
                driver_physics_step_block(&drv[c], preLsm[c], postLsm[c], nF);
            }

            pos += nF;
            secFrames += nF;
            if (secFrames == 48000U) {
                int ph = torture_phase_for_sec(curSec);
                AudioUnitParameterValue mpwr = 0, hlth = 0;
                AudioUnitGetParameter(boxes[IDX_LSM].au, 1073741824, kAudioUnitScope_Global, 0, &mpwr);
                AudioUnitGetParameter(boxes[IDX_LSM].au, 1073741825, kAudioUnitScope_Global, 0, &hlth);
                fprintf(fcsv, "%d,%d,%.4f,%.0f", curSec + 1, ph, mpwr, hlth);
                for (int c = 0; c < nOut; c++) {
                    DriverSecStats st = driver_physics_flush_sec(&drv[c]);
                    fprintf(fcsv, ",%.5f,%.5f,%.5f,%.3f,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%.2f,%.4f",
                            st.in_rms, st.out_rms, st.out_peak, st.gain_db,
                            st.p_cold_w, st.p_hot_w,
                            st.tc_cold, st.tm_cold, st.tc_hot, st.tm_hot,
                            st.x_pct_xmax, st.v_peak_ms);
                }
                fprintf(fcsv, "\n");
                curSec++;
                secFrames = 0;
            }
        }
        fclose(fcsv);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double wall = (double)(t1.tv_sec - t0.tv_sec) + 1e-9 * (double)(t1.tv_nsec - t0.tv_nsec);
        fprintf(stderr, "[DONE] %s %ds in %.2fs wall (%.1fx realtime) -> %s\n",
                mode, totalSecs, wall, (double)totalSecs / wall, csvPath);
        return 0;
    }
}
