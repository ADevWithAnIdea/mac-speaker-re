#import <AudioToolbox/AudioToolbox.h>
#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef void (*RegisterFn)(void);

typedef struct {
    const char *name;
    OSType type;
    OSType subtype;
    OSType mfr;
    int chIn;
    int chOut;
    AudioUnit au;
    BOOL bypassed;
    float **inBuf; // private non-interleaved input buffers [chIn][blockSize]
    int blockSize;
    UInt32 curFrames;
} Box;

static OSStatus inputRenderCB(void *inRefCon,
                              AudioUnitRenderActionFlags *ioActionFlags,
                              const AudioTimeStamp *inTimeStamp,
                              UInt32 inBusNumber,
                              UInt32 inNumberFrames,
                              AudioBufferList *ioData) {
    (void)ioActionFlags;
    (void)inTimeStamp;
    (void)inBusNumber;
    Box *b = (Box *)inRefCon;
    UInt32 n = inNumberFrames;
    for (UInt32 c = 0; c < ioData->mNumberBuffers; c++) {
        float *dst = (float *)ioData->mBuffers[c].mData;
        if ((int)c < b->chIn && b->inBuf[c]) {
            UInt32 copyN = n < b->curFrames ? n : b->curFrames;
            memcpy(dst, b->inBuf[c], copyN * sizeof(float));
            if (copyN < n) {
                memset(dst + copyN, 0, (n - copyN) * sizeof(float));
            }
        } else {
            memset(dst, 0, n * sizeof(float));
        }
        ioData->mBuffers[c].mDataByteSize = n * sizeof(float);
    }
    return noErr;
}

static AudioStreamBasicDescription makeNonInterleavedF32(double sr, int ch) {
    AudioStreamBasicDescription asbd;
    memset(&asbd, 0, sizeof(asbd));
    asbd.mSampleRate = sr;
    asbd.mFormatID = kAudioFormatLinearPCM;
    asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved;
    asbd.mBytesPerPacket = sizeof(float);
    asbd.mFramesPerPacket = 1;
    asbd.mBytesPerFrame = sizeof(float);
    asbd.mChannelsPerFrame = (UInt32)ch;
    asbd.mBitsPerChannel = 32;
    return asbd;
}

static OSStatus initBox(Box *b, NSDictionary *effectsByName, NSDictionary *flowDict, int blockSize) {
    b->blockSize = blockSize;
    b->inBuf = (float **)calloc((size_t)b->chIn, sizeof(float *));
    for (int c = 0; c < b->chIn; c++) {
        b->inBuf[c] = (float *)calloc((size_t)blockSize, sizeof(float));
    }

    AudioComponentDescription desc;
    memset(&desc, 0, sizeof(desc));
    desc.componentType = b->type;
    desc.componentSubType = b->subtype;
    desc.componentManufacturer = b->mfr;

    AudioComponent comp = AudioComponentFindNext(NULL, &desc);
    if (!comp) {
        fprintf(stderr, "ERROR: AudioComponentFindNext failed for %s\n", b->name);
        return -1;
    }
    OSStatus st = AudioComponentInstanceNew(comp, &b->au);
    if (st != noErr) {
        fprintf(stderr, "ERROR: AudioComponentInstanceNew failed for %s: %d\n", b->name, (int)st);
        return st;
    }

    UInt32 maxFrames = (UInt32)blockSize;
    st = AudioUnitSetProperty(b->au, kAudioUnitProperty_MaximumFramesPerSlice,
                              kAudioUnitScope_Global, 0, &maxFrames, sizeof(maxFrames));
    if (st != noErr) {
        fprintf(stderr, "WARN: MaximumFramesPerSlice %s: %d\n", b->name, (int)st);
    }

    AudioStreamBasicDescription inFmt = makeNonInterleavedF32(48000.0, b->chIn);
    AudioStreamBasicDescription outFmt = makeNonInterleavedF32(48000.0, b->chOut);
    st = AudioUnitSetProperty(b->au, kAudioUnitProperty_StreamFormat,
                              kAudioUnitScope_Input, 0, &inFmt, sizeof(inFmt));
    if (st != noErr) {
        fprintf(stderr, "ERROR: StreamFormat Input %s (%dch): %d\n", b->name, b->chIn, (int)st);
        return st;
    }
    st = AudioUnitSetProperty(b->au, kAudioUnitProperty_StreamFormat,
                              kAudioUnitScope_Output, 0, &outFmt, sizeof(outFmt));
    if (st != noErr) {
        fprintf(stderr, "ERROR: StreamFormat Output %s (%dch): %d\n", b->name, b->chOut, (int)st);
        return st;
    }

    NSDictionary *eff = effectsByName[[NSString stringWithUTF8String:b->name]];
    if (!eff) {
        fprintf(stderr, "ERROR: Missing effect %s in austrip\n", b->name);
        return -1;
    }
    NSDictionary *preset = eff[@"aupreset"];
    CFPropertyListRef plistRef = (__bridge CFPropertyListRef)preset;
    st = AudioUnitSetProperty(b->au, kAudioUnitProperty_ClassInfo,
                              kAudioUnitScope_Global, 0, &plistRef, sizeof(plistRef));
    if (st != noErr) {
        fprintf(stderr, "ERROR: ClassInfo %s: %d\n", b->name, (int)st);
        return st;
    }

    if (strcmp(b->name, "LSM") == 0) {
        if (flowDict) {
            CFDictionaryRef fdRef = (__bridge CFDictionaryRef)flowDict;
            st = AudioUnitSetProperty(b->au, 6632, kAudioUnitScope_Global, 0, &fdRef, sizeof(fdRef));
            if (st != noErr) {
                fprintf(stderr, "ERROR: LSM prop 6632: %d\n", (int)st);
                return st;
            }
        }
        UInt32 one = 1;
        st = AudioUnitSetProperty(b->au, 64004, kAudioUnitScope_Global, 0, &one, sizeof(one));
        if (st != noErr) {
            fprintf(stderr, "WARN: LSM prop 64004: %d\n", (int)st);
        }
    }

    AURenderCallbackStruct cb;
    cb.inputProc = inputRenderCB;
    cb.inputProcRefCon = b;
    st = AudioUnitSetProperty(b->au, kAudioUnitProperty_SetRenderCallback,
                              kAudioUnitScope_Input, 0, &cb, sizeof(cb));
    if (st != noErr) {
        fprintf(stderr, "ERROR: SetRenderCallback %s: %d\n", b->name, (int)st);
        return st;
    }

    st = AudioUnitInitialize(b->au);
    if (st != noErr) {
        fprintf(stderr, "ERROR: AudioUnitInitialize %s: %d\n", b->name, (int)st);
        return st;
    }

    // XTC post-init fix (documented in MACOS-AUDIO-STACK.md §5.2):
    // Read XTC global param 0 after AudioUnitInitialize and write the same value back.
    if (strcmp(b->name, "XTC") == 0) {
        AudioUnitParameterValue v = 0;
        st = AudioUnitGetParameter(b->au, 0, kAudioUnitScope_Global, 0, &v);
        if (st == noErr) {
            st = AudioUnitSetParameter(b->au, 0, kAudioUnitScope_Global, 0, v, 0);
            if (st != noErr) {
                fprintf(stderr, "WARN: XTC post-init set param 0 failed: %d\n", (int)st);
            }
        } else {
            fprintf(stderr, "WARN: XTC post-init get param 0 failed: %d\n", (int)st);
        }
    }

    return noErr;
}

static OSStatus renderBox(Box *b, float **inCh, float **outCh, UInt32 nFrames, double sampleTime) {
    if (b->bypassed) {
        int ch = b->chOut < b->chIn ? b->chOut : b->chIn;
        for (int c = 0; c < ch; c++) {
            memcpy(outCh[c], inCh[c], nFrames * sizeof(float));
        }
        for (int c = ch; c < b->chOut; c++) {
            memset(outCh[c], 0, nFrames * sizeof(float));
        }
        return noErr;
    }

    // Private copy of input to prevent in-place aliasing
    b->curFrames = nFrames;
    for (int c = 0; c < b->chIn; c++) {
        memcpy(b->inBuf[c], inCh[c], nFrames * sizeof(float));
    }

    size_t ablSize = offsetof(AudioBufferList, mBuffers[0]) + (size_t)b->chOut * sizeof(AudioBuffer);
    AudioBufferList *abl = (AudioBufferList *)alloca(ablSize);
    abl->mNumberBuffers = (UInt32)b->chOut;
    for (int c = 0; c < b->chOut; c++) {
        abl->mBuffers[c].mNumberChannels = 1;
        abl->mBuffers[c].mDataByteSize = nFrames * sizeof(float);
        abl->mBuffers[c].mData = outCh[c];
    }

    AudioUnitRenderActionFlags flags = 0;
    AudioTimeStamp ts;
    memset(&ts, 0, sizeof(ts));
    ts.mSampleTime = sampleTime;
    ts.mFlags = kAudioTimeStampSampleTimeValid;

    return AudioUnitRender(b->au, &flags, &ts, 0, nFrames, abl);
}

static void writeInterleavedTap(FILE *fp, float **chBufs, int nCh, UInt32 nFrames, float *scratch) {
    if (!fp) return;
    for (UInt32 i = 0; i < nFrames; i++) {
        for (int c = 0; c < nCh; c++) {
            scratch[i * (UInt32)nCh + (UInt32)c] = chBufs[c][i];
        }
    }
    fwrite(scratch, sizeof(float), (size_t)nFrames * (size_t)nCh, fp);
}

static void dumpIntrospect(FILE *fp, Box *boxes, int nBoxes) {
    for (int i = 0; i < nBoxes; i++) {
        Box *b = &boxes[i];
        Float64 latency = -1.0, tail = -1.0;
        UInt32 sz = sizeof(Float64);
        AudioUnitGetProperty(b->au, kAudioUnitProperty_Latency, kAudioUnitScope_Global, 0, &latency, &sz);
        sz = sizeof(Float64);
        AudioUnitGetProperty(b->au, kAudioUnitProperty_TailTime, kAudioUnitScope_Global, 0, &tail, &sz);
        fprintf(fp, "========================================\n");
        fprintf(fp, "BOX: %s (in=%d out=%d) latency=%.6fs (%.2f samp) tail=%.6fs\n",
                b->name, b->chIn, b->chOut, latency, latency * 48000.0, tail);

        UInt32 propSize = 0;
        Boolean writable = false;
        OSStatus st = AudioUnitGetPropertyInfo(b->au, kAudioUnitProperty_ParameterList,
                                               kAudioUnitScope_Global, 0, &propSize, &writable);
        if (st != noErr || propSize == 0) {
            fprintf(fp, "  (no global parameters, st=%d)\n", (int)st);
            continue;
        }
        UInt32 count = propSize / sizeof(AudioUnitParameterID);
        AudioUnitParameterID *ids = (AudioUnitParameterID *)malloc(propSize);
        st = AudioUnitGetProperty(b->au, kAudioUnitProperty_ParameterList,
                                  kAudioUnitScope_Global, 0, ids, &propSize);
        fprintf(fp, "  Global parameter count: %u\n", count);
        for (UInt32 p = 0; p < count; p++) {
            AudioUnitParameterInfo info;
            memset(&info, 0, sizeof(info));
            UInt32 infoSize = sizeof(info);
            OSStatus ist = AudioUnitGetProperty(b->au, kAudioUnitProperty_ParameterInfo,
                                                kAudioUnitScope_Global, ids[p], &info, &infoSize);
            AudioUnitParameterValue val = NAN;
            AudioUnitGetParameter(b->au, ids[p], kAudioUnitScope_Global, 0, &val);
            char nameBuf[256] = "";
            if (ist == noErr) {
                if ((info.flags & kAudioUnitParameterFlag_HasCFNameString) && info.cfNameString) {
                    CFStringGetCString(info.cfNameString, nameBuf, sizeof(nameBuf), kCFStringEncodingUTF8);
                    if (info.flags & kAudioUnitParameterFlag_CFNameRelease) {
                        CFRelease(info.cfNameString);
                    }
                } else {
                    strncpy(nameBuf, info.name, sizeof(nameBuf) - 1);
                }
                if (info.unit == kAudioUnitParameterUnit_CustomUnit && info.unitName) {
                    CFRelease(info.unitName);
                }
            }
            fprintf(fp, "  [%10u] %-48s val=%12.6g  min=%10.5g  max=%10.5g  def=%10.5g  unit=%u\n",
                    ids[p], nameBuf, val, info.minValue, info.maxValue, info.defaultValue, (unsigned)info.unit);
        }
        free(ids);
    }
}

static float *readInputAudio(const char *path, int rawCh, size_t *outFrames, int *outCh) {
    size_t len = strlen(path);
    if (len >= 4 && strcmp(path + len - 4, ".f32") == 0) {
        FILE *fp = fopen(path, "rb");
        if (!fp) {
            fprintf(stderr, "ERROR: Cannot open %s\n", path);
            return NULL;
        }
        fseek(fp, 0, SEEK_END);
        long bytes = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        int ch = rawCh > 0 ? rawCh : 2;
        size_t nFloats = (size_t)bytes / sizeof(float);
        size_t nFrames = nFloats / (size_t)ch;
        float *buf = (float *)malloc(nFrames * (size_t)ch * sizeof(float));
        fread(buf, sizeof(float), nFrames * (size_t)ch, fp);
        fclose(fp);
        *outFrames = nFrames;
        *outCh = ch;
        return buf;
    }

    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    ExtAudioFileRef eaf = NULL;
    OSStatus st = ExtAudioFileOpenURL((__bridge CFURLRef)url, &eaf);
    if (st != noErr) {
        fprintf(stderr, "ERROR: ExtAudioFileOpenURL(%s) failed: %d\n", path, (int)st);
        return NULL;
    }

    AudioStreamBasicDescription fileFmt;
    UInt32 sz = sizeof(fileFmt);
    ExtAudioFileGetProperty(eaf, kExtAudioFileProperty_FileDataFormat, &sz, &fileFmt);

    SInt64 fileFrames = 0;
    sz = sizeof(fileFrames);
    ExtAudioFileGetProperty(eaf, kExtAudioFileProperty_FileLengthFrames, &sz, &fileFrames);

    int ch = (rawCh > 0) ? rawCh : (int)fileFmt.mChannelsPerFrame;
    if (ch != 2 && ch != 4) ch = 2;

    AudioStreamBasicDescription clientFmt;
    memset(&clientFmt, 0, sizeof(clientFmt));
    clientFmt.mSampleRate = 48000.0;
    clientFmt.mFormatID = kAudioFormatLinearPCM;
    clientFmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    clientFmt.mBytesPerPacket = (UInt32)(ch * (int)sizeof(float));
    clientFmt.mFramesPerPacket = 1;
    clientFmt.mBytesPerFrame = (UInt32)(ch * (int)sizeof(float));
    clientFmt.mChannelsPerFrame = (UInt32)ch;
    clientFmt.mBitsPerChannel = 32;

    st = ExtAudioFileSetProperty(eaf, kExtAudioFileProperty_ClientDataFormat, sizeof(clientFmt), &clientFmt);
    if (st != noErr) {
        fprintf(stderr, "ERROR: ExtAudioFileSetProperty ClientDataFormat failed: %d\n", (int)st);
        ExtAudioFileDispose(eaf);
        return NULL;
    }

    size_t estFrames = (size_t)((double)fileFrames * (48000.0 / (fileFmt.mSampleRate > 0 ? fileFmt.mSampleRate : 48000.0))) + 4096;
    size_t cap = estFrames;
    float *buf = (float *)malloc(cap * (size_t)ch * sizeof(float));
    size_t total = 0;
    const UInt32 chunk = 4096;

    while (1) {
        if (total + chunk > cap) {
            cap *= 2;
            buf = (float *)realloc(buf, cap * (size_t)ch * sizeof(float));
        }
        AudioBufferList abl;
        abl.mNumberBuffers = 1;
        abl.mBuffers[0].mNumberChannels = (UInt32)ch;
        abl.mBuffers[0].mDataByteSize = chunk * (UInt32)ch * sizeof(float);
        abl.mBuffers[0].mData = buf + total * (size_t)ch;
        UInt32 ioFrames = chunk;
        st = ExtAudioFileRead(eaf, &ioFrames, &abl);
        if (st != noErr || ioFrames == 0) break;
        total += ioFrames;
    }
    ExtAudioFileDispose(eaf);
    *outFrames = total;
    *outCh = ch;
    return buf;
}

typedef struct {
    char box[64];
    UInt32 paramID;
    float value;
} ParamOverride;

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options] <input.wav|input.f32> [output.f32]\n"
            "  -s <austrip>      Path to builtin_speaker_out_general.austrip\n"
            "  -f <flow.plist>   Path to aid37-aufx-flow-appl.plist\n"
            "  -v <mvsc>         Volume scalar (default 1.0)\n"
            "  -m <mmut>         Mute (0 or 1, default 0)\n"
            "  -b <blocksize>    Block size (default 512)\n"
            "  -P <off|default>  LSM protection / mitigation (default: off)\n"
            "  -q <off|on>       LSM pilot tones (default: off)\n"
            "  -T <tap_dir>      Directory to dump all 11 stage taps (00_in..10_LSM.f32)\n"
            "  -x <box1,box2>    Bypass comma-separated boxes\n"
            "  -O <box>          Isolated single-box mode (runs ONLY this box, writes output.f32)\n"
            "  -c <2|4>          Input channel count for raw .f32\n"
            "  -p <Box:id=val>   Override global parameter (repeatable)\n"
            "  -I <path>         Dump public AU parameter introspection to file (can run without input)\n"
            "  -d <pace_us>      Sleep microseconds per block (default 0)\n",
            prog);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *stripPath = "/System/Library/Audio/Tunings/AID37/DSP/Strips/builtin_speaker_out_general.austrip";
        const char *flowPath = "/System/Library/Audio/Tunings/AID37/DSP/Strips/aid37-aufx-flow-appl.plist";
        float mvsc = 1.0f;
        float mmut = 0.0f;
        int blockSize = 512;
        BOOL protectionOff = YES;
        BOOL pilotOff = YES;
        const char *tapDir = NULL;
        const char *bypassList = NULL;
        const char *onlyBox = NULL;
        const char *introspectPath = NULL;
        int rawCh = 0;
        int paceUs = 0;
        ParamOverride overrides[128];
        int nOverrides = 0;

        int opt;
        while ((opt = getopt(argc, argv, "s:f:v:m:b:P:q:T:x:O:c:p:I:d:h")) != -1) {
            switch (opt) {
                case 's': stripPath = optarg; break;
                case 'f': flowPath = optarg; break;
                case 'v': mvsc = strtof(optarg, NULL); break;
                case 'm': mmut = strtof(optarg, NULL); break;
                case 'b': blockSize = atoi(optarg); break;
                case 'P': protectionOff = (strcmp(optarg, "off") == 0); break;
                case 'q': pilotOff = (strcmp(optarg, "off") == 0); break;
                case 'T': tapDir = optarg; break;
                case 'x': bypassList = optarg; break;
                case 'O': onlyBox = optarg; break;
                case 'c': rawCh = atoi(optarg); break;
                case 'I': introspectPath = optarg; break;
                case 'd': paceUs = atoi(optarg); break;
                case 'p': {
                    if (nOverrides < 128) {
                        const char *colon = strchr(optarg, ':');
                        const char *eq = strchr(optarg, '=');
                        if (colon && eq && colon < eq) {
                            size_t blen = (size_t)(colon - optarg);
                            if (blen >= sizeof(overrides[nOverrides].box)) blen = sizeof(overrides[nOverrides].box) - 1;
                            memcpy(overrides[nOverrides].box, optarg, blen);
                            overrides[nOverrides].box[blen] = '\0';
                            overrides[nOverrides].paramID = (UInt32)strtoul(colon + 1, NULL, 10);
                            overrides[nOverrides].value = strtof(eq + 1, NULL);
                            nOverrides++;
                        }
                    }
                    break;
                }
                default:
                    usage(argv[0]);
                    return 1;
            }
        }

        // Load AudioDSP internal units via the documented registration functions
        void *handle = dlopen("/System/Library/Components/AudioDSP.component/Contents/MacOS/AudioDSP", RTLD_NOW);
        if (!handle) {
            fprintf(stderr, "ERROR: dlopen AudioDSP failed: %s\n", dlerror());
            return 1;
        }
        RegisterFn regInt = (RegisterFn)dlsym(handle, "RegisterAudioUnits_Internal");
        RegisterFn regUnsearch = (RegisterFn)dlsym(handle, "RegisterAudioUnits_InternalUnsearchable");
        if (!regInt || !regUnsearch) {
            fprintf(stderr, "ERROR: Missing RegisterAudioUnits_Internal* symbols\n");
            return 1;
        }
        regInt();
        regUnsearch();

        // Load austrip and flow plist
        NSData *stripData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:stripPath]];
        if (!stripData) {
            fprintf(stderr, "ERROR: Failed to read strip %s\n", stripPath);
            return 1;
        }
        NSDictionary *strip = [NSPropertyListSerialization propertyListWithData:stripData options:0 format:NULL error:NULL];
        NSArray *effects = strip[@"strips"][0][@"effects"];
        NSMutableDictionary *effectsByName = [NSMutableDictionary dictionary];
        for (NSDictionary *e in effects) {
            effectsByName[e[@"displayname"]] = e;
        }

        NSDictionary *flowDict = nil;
        if (flowPath && strlen(flowPath) > 0) {
            NSData *flowData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:flowPath]];
            if (flowData) {
                flowDict = [NSPropertyListSerialization propertyListWithData:flowData options:0 format:NULL error:NULL];
            }
        }

        Box boxes[] = {
            {"Norm",           'aufx', 'ldnm', 'appl', 2, 2, NULL, NO, NULL, 0, 0},
            {"VirtBass",       'aufx', 'vben', 'appl', 2, 2, NULL, NO, NULL, 0, 0},
            {"Tone1",          'aufx', 'tmst', 'appl', 2, 2, NULL, NO, NULL, 0, 0},
            {"XTC",            'aufx', 'axtc', 'appl', 2, 2, NULL, NO, NULL, 0, 0},
            {"Tone2",          'aufx', 'tmst', 'appl', 2, 2, NULL, NO, NULL, 0, 0},
            {"AUVolumeTaper",  'aufx', 'volt', 'appl', 2, 2, NULL, NO, NULL, 0, 0},
            {"Comp",           'aufx', 'mstk', 'appl', 2, 2, NULL, NO, NULL, 0, 0},
            {"Tone3",          'aufx', 'tmst', 'appl', 4, 4, NULL, NO, NULL, 0, 0},
            {"ControlFreakLF", 'aufx', 'cfrk', 'appl', 2, 2, NULL, NO, NULL, 0, 0},
            {"ControlFreakHF", 'aufx', 'cfrk', 'appl', 2, 2, NULL, NO, NULL, 0, 0},
            {"LSM",            'aufx', 'lsm2', 'appl', 4, 4, NULL, NO, NULL, 0, 0},
        };
        const int nBoxes = (int)(sizeof(boxes) / sizeof(boxes[0]));

        // Initialize all boxes (or only the target box in -O mode)
        for (int i = 0; i < nBoxes; i++) {
            if (onlyBox && strcmp(boxes[i].name, onlyBox) != 0) continue;
            if (initBox(&boxes[i], effectsByName, flowDict, blockSize) != noErr) {
                return 1;
            }
        }

        // Apply bypass flags
        if (bypassList) {
            char *dup = strdup(bypassList);
            char *tok = strtok(dup, ",");
            while (tok) {
                for (int i = 0; i < nBoxes; i++) {
                    if (strcmp(boxes[i].name, tok) == 0) boxes[i].bypassed = YES;
                }
                tok = strtok(NULL, ",");
            }
            free(dup);
        }

        // Apply graph bindings: mvsc -> AUVolumeTaper param 4, Tone1/2/3 param 3; mmut -> AUVolumeTaper param 0
        for (int i = 0; i < nBoxes; i++) {
            if (!boxes[i].au) continue;
            if (strcmp(boxes[i].name, "AUVolumeTaper") == 0) {
                AudioUnitSetParameter(boxes[i].au, 4, kAudioUnitScope_Global, 0, mvsc, 0);
                AudioUnitSetParameter(boxes[i].au, 0, kAudioUnitScope_Global, 0, mmut, 0);
            } else if (strcmp(boxes[i].name, "Tone1") == 0 ||
                       strcmp(boxes[i].name, "Tone2") == 0 ||
                       strcmp(boxes[i].name, "Tone3") == 0) {
                AudioUnitSetParameter(boxes[i].au, 3, kAudioUnitScope_Global, 0, mvsc, 0);
            } else if (strcmp(boxes[i].name, "LSM") == 0) {
                if (protectionOff) {
                    AudioUnitSetParameter(boxes[i].au, 1048579, kAudioUnitScope_Global, 0, 0.0f, 0);
                }
                if (pilotOff) {
                    AudioUnitSetParameter(boxes[i].au, 1024, kAudioUnitScope_Global, 0, 0.0f, 0);
                    AudioUnitSetParameter(boxes[i].au, 22528, kAudioUnitScope_Global, 0, 0.0f, 0);
                    AudioUnitSetParameter(boxes[i].au, 23552, kAudioUnitScope_Global, 0, 0.0f, 0);
                }
            }
        }

        // Apply explicit overrides
        for (int k = 0; k < nOverrides; k++) {
            for (int i = 0; i < nBoxes; i++) {
                if (boxes[i].au && strcmp(boxes[i].name, overrides[k].box) == 0) {
                    OSStatus st = AudioUnitSetParameter(boxes[i].au, overrides[k].paramID,
                                                        kAudioUnitScope_Global, 0, overrides[k].value, 0);
                    if (st != noErr) {
                        fprintf(stderr, "WARN: override %s:%u=%g failed: %d\n",
                                overrides[k].box, overrides[k].paramID, overrides[k].value, (int)st);
                    }
                }
            }
        }

        // Introspect if requested
        if (introspectPath) {
            FILE *ifp = fopen(introspectPath, "w");
            if (!ifp) {
                fprintf(stderr, "ERROR: Cannot open introspect file %s\n", introspectPath);
                return 1;
            }
            dumpIntrospect(ifp, boxes, nBoxes);
            fclose(ifp);
            if (optind >= argc) return 0;
        }

        if (optind >= argc) {
            usage(argv[0]);
            return 1;
        }
        const char *inPath = argv[optind];
        const char *outPath = (optind + 1 < argc) ? argv[optind + 1] : NULL;

        size_t totalFrames = 0;
        int inCh = 0;
        float *inInterleaved = readInputAudio(inPath, rawCh, &totalFrames, &inCh);
        if (!inInterleaved) return 1;

        float *scratch = (float *)malloc((size_t)blockSize * 4 * sizeof(float));

        // Isolated single-box mode
        if (onlyBox) {
            Box *target = NULL;
            for (int i = 0; i < nBoxes; i++) {
                if (strcmp(boxes[i].name, onlyBox) == 0) { target = &boxes[i]; break; }
            }
            if (!target || !target->au) {
                fprintf(stderr, "ERROR: Unknown box %s\n", onlyBox);
                return 1;
            }
            FILE *ofp = outPath ? fopen(outPath, "wb") : NULL;
            float *inB[4] = {0}, *outB[4] = {0};
            for (int c = 0; c < 4; c++) {
                inB[c] = (float *)calloc((size_t)blockSize, sizeof(float));
                outB[c] = (float *)calloc((size_t)blockSize, sizeof(float));
            }
            size_t pos = 0;
            while (pos < totalFrames) {
                UInt32 n = (UInt32)((totalFrames - pos) < (size_t)blockSize ? (totalFrames - pos) : (size_t)blockSize);
                for (UInt32 i = 0; i < n; i++) {
                    if (inCh == target->chIn) {
                        for (int c = 0; c < target->chIn; c++) {
                            float v = inInterleaved[(pos + i) * (size_t)inCh + (size_t)c];
                            inB[c][i] = isfinite(v) ? v : 0.0f;
                        }
                    } else if (inCh == 2 && target->chIn == 4) {
                        float l = inInterleaved[(pos + i) * 2 + 0];
                        float r = inInterleaved[(pos + i) * 2 + 1];
                        inB[0][i] = isfinite(l) ? l : 0.0f;
                        inB[1][i] = isfinite(r) ? r : 0.0f;
                        inB[2][i] = isfinite(l) ? l : 0.0f;
                        inB[3][i] = isfinite(r) ? r : 0.0f;
                    }
                }
                OSStatus st = renderBox(target, inB, outB, n, (double)pos);
                if (st != noErr) {
                    fprintf(stderr, "ERROR: renderBox(%s) failed at frame %zu: %d\n", target->name, pos, (int)st);
                    return 1;
                }
                writeInterleavedTap(ofp, outB, target->chOut, n, scratch);
                pos += n;
                if (paceUs > 0) usleep((useconds_t)paceUs);
            }
            if (ofp) fclose(ofp);
            free(inInterleaved);
            free(scratch);
            return 0;
        }

        // Full graph mode
        const char *tapNames[11] = {
            "00_in.f32",
            "01_Norm.f32",
            "02_VirtBass.f32",
            "03_Tone1.f32",
            "04_XTC.f32",
            "05_Tone2.f32",
            "06_AUVolumeTaper.f32",
            "07_Comp.f32",
            "08_Tone3.f32",
            "09_ControlFreak.f32",
            "10_LSM.f32",
        };
        FILE *taps[11] = {0};
        if (tapDir) {
            char pbuf[1024];
            for (int t = 0; t < 11; t++) {
                snprintf(pbuf, sizeof(pbuf), "%s/%s", tapDir, tapNames[t]);
                taps[t] = fopen(pbuf, "wb");
                if (!taps[t]) {
                    fprintf(stderr, "ERROR: Cannot open tap file %s\n", pbuf);
                    return 1;
                }
            }
        }
        FILE *ofp = outPath ? fopen(outPath, "wb") : NULL;

        // Allocate non-interleaved stage buffers
        float *b2a[2], *b2b[2], *b4a[4], *b4b[4], *b4c[4];
        for (int c = 0; c < 2; c++) {
            b2a[c] = (float *)calloc((size_t)blockSize, sizeof(float));
            b2b[c] = (float *)calloc((size_t)blockSize, sizeof(float));
        }
        for (int c = 0; c < 4; c++) {
            b4a[c] = (float *)calloc((size_t)blockSize, sizeof(float));
            b4b[c] = (float *)calloc((size_t)blockSize, sizeof(float));
            b4c[c] = (float *)calloc((size_t)blockSize, sizeof(float));
        }

        size_t pos = 0;
        while (pos < totalFrames) {
            UInt32 n = (UInt32)((totalFrames - pos) < (size_t)blockSize ? (totalFrames - pos) : (size_t)blockSize);

            // 00_in + NFP
            for (UInt32 i = 0; i < n; i++) {
                float l = inInterleaved[(pos + i) * (size_t)inCh + 0];
                float r = (inCh > 1) ? inInterleaved[(pos + i) * (size_t)inCh + 1] : l;
                b2a[0][i] = isfinite(l) ? l : 0.0f;
                b2a[1][i] = isfinite(r) ? r : 0.0f;
            }
            writeInterleavedTap(taps[0], b2a, 2, n, scratch);

            // 01_Norm
            if (renderBox(&boxes[0], b2a, b2b, n, (double)pos) != noErr) return 1;
            writeInterleavedTap(taps[1], b2b, 2, n, scratch);

            // 02_VirtBass
            if (renderBox(&boxes[1], b2b, b2a, n, (double)pos) != noErr) return 1;
            writeInterleavedTap(taps[2], b2a, 2, n, scratch);

            // 03_Tone1
            if (renderBox(&boxes[2], b2a, b2b, n, (double)pos) != noErr) return 1;
            writeInterleavedTap(taps[3], b2b, 2, n, scratch);

            // leftBalance / rightBalance are 0 dB -> pass through

            // 04_XTC
            if (renderBox(&boxes[3], b2b, b2a, n, (double)pos) != noErr) return 1;
            writeInterleavedTap(taps[4], b2a, 2, n, scratch);

            // 05_Tone2
            if (renderBox(&boxes[4], b2a, b2b, n, (double)pos) != noErr) return 1;
            writeInterleavedTap(taps[5], b2b, 2, n, scratch);

            // 06_AUVolumeTaper
            if (renderBox(&boxes[5], b2b, b2a, n, (double)pos) != noErr) return 1;
            writeInterleavedTap(taps[6], b2a, 2, n, scratch);

            // 07_Comp
            if (renderBox(&boxes[6], b2a, b2b, n, (double)pos) != noErr) return 1;
            writeInterleavedTap(taps[7], b2b, 2, n, scratch);

            // EQSplit -> toneJoin: L -> 0,2; R -> 1,3
            memcpy(b4a[0], b2b[0], n * sizeof(float));
            memcpy(b4a[1], b2b[1], n * sizeof(float));
            memcpy(b4a[2], b2b[0], n * sizeof(float));
            memcpy(b4a[3], b2b[1], n * sizeof(float));

            // 08_Tone3 (4ch)
            if (renderBox(&boxes[7], b4a, b4b, n, (double)pos) != noErr) return 1;
            writeInterleavedTap(taps[8], b4b, 4, n, scratch);

            // 09_ControlFreak: LF on ch 0,1; HF on ch 2,3
            float *lfIn[2] = {b4b[0], b4b[1]};
            float *lfOut[2] = {b4c[0], b4c[1]};
            float *hfIn[2] = {b4b[2], b4b[3]};
            float *hfOut[2] = {b4c[2], b4c[3]};
            if (renderBox(&boxes[8], lfIn, lfOut, n, (double)pos) != noErr) return 1;
            if (renderBox(&boxes[9], hfIn, hfOut, n, (double)pos) != noErr) return 1;
            writeInterleavedTap(taps[9], b4c, 4, n, scratch);

            // 10_LSM (4ch)
            if (renderBox(&boxes[10], b4c, b4a, n, (double)pos) != noErr) return 1;
            writeInterleavedTap(taps[10], b4a, 4, n, scratch);
            writeInterleavedTap(ofp, b4a, 4, n, scratch);

            pos += n;
            if (paceUs > 0) usleep((useconds_t)paceUs);
        }

        for (int t = 0; t < 11; t++) {
            if (taps[t]) fclose(taps[t]);
        }
        if (ofp) fclose(ofp);
        free(inInterleaved);
        free(scratch);
        return 0;
    }
}
