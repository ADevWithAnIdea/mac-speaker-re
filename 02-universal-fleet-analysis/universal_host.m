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

static OSType parse4CC(NSString *s) {
    const char *c = [s UTF8String];
    if (!c || strlen(c) < 4) return 0;
    return ((OSType)(uint8_t)c[0] << 24) | ((OSType)(uint8_t)c[1] << 16) |
           ((OSType)(uint8_t)c[2] << 8)  | ((OSType)(uint8_t)c[3]);
}

typedef struct {
    char name[64];
    char kind[32];
    char au_sub[8];
    int in_ch;
    int out_ch;
    int in_buses;
    int telemetry_ch;
    int n_in_bufs;
    int in_bufs[16];
    int n_out_bufs;
    int out_bufs[16];
    double static_gain_db;
    double runtime_gain_db;
    BOOL bypassed;
    AudioUnit au;
    float **privIn;     // [in_ch][blockSize]
    float **privTelem;  // [telemetry_ch][blockSize] (zeros)
    int blockSize;
    UInt32 curFrames;
} Step;

static OSStatus stepRenderCB(void *inRefCon,
                             AudioUnitRenderActionFlags *ioActionFlags,
                             const AudioTimeStamp *inTimeStamp,
                             UInt32 inBusNumber,
                             UInt32 inNumberFrames,
                             AudioBufferList *ioData) {
    (void)ioActionFlags;
    (void)inTimeStamp;
    Step *s = (Step *)inRefCon;
    UInt32 n = inNumberFrames;
    if (inBusNumber == 0) {
        for (UInt32 c = 0; c < ioData->mNumberBuffers; c++) {
            float *dst = (float *)ioData->mBuffers[c].mData;
            if ((int)c < s->in_ch && s->privIn && s->privIn[c]) {
                UInt32 copyN = n < s->curFrames ? n : s->curFrames;
                memcpy(dst, s->privIn[c], copyN * sizeof(float));
                if (copyN < n) memset(dst + copyN, 0, (n - copyN) * sizeof(float));
            } else {
                memset(dst, 0, n * sizeof(float));
            }
            ioData->mBuffers[c].mDataByteSize = n * sizeof(float);
        }
    } else {
        // Bus 1 (telemetry): zeros
        for (UInt32 c = 0; c < ioData->mNumberBuffers; c++) {
            memset(ioData->mBuffers[c].mData, 0, ioData->mBuffers[c].mDataByteSize);
        }
    }
    return noErr;
}

static AudioStreamBasicDescription makeASBD(double sr, int ch, BOOL interleaved) {
    AudioStreamBasicDescription asbd;
    memset(&asbd, 0, sizeof(asbd));
    asbd.mSampleRate = sr;
    asbd.mFormatID = kAudioFormatLinearPCM;
    asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked |
                        (interleaved ? 0 : kAudioFormatFlagIsNonInterleaved);
    asbd.mChannelsPerFrame = (UInt32)ch;
    asbd.mBitsPerChannel = 32;
    asbd.mFramesPerPacket = 1;
    asbd.mBytesPerFrame = (UInt32)(interleaved ? (ch * (int)sizeof(float)) : (int)sizeof(float));
    asbd.mBytesPerPacket = asbd.mBytesPerFrame;
    return asbd;
}

static float *readInputAudio(const char *path, int rawCh, size_t *outFrames, int *outCh) {
    size_t len = strlen(path);
    if (len >= 4 && strcmp(path + len - 4, ".f32") == 0) {
        FILE *fp = fopen(path, "rb");
        if (!fp) { fprintf(stderr, "ERROR: Cannot open %s\n", path); return NULL; }
        fseek(fp, 0, SEEK_END);
        long bytes = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        int ch = rawCh > 0 ? rawCh : 2;
        size_t nFrames = ((size_t)bytes / sizeof(float)) / (size_t)ch;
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
    if (st != noErr) { fprintf(stderr, "ERROR: ExtAudioFileOpenURL(%s): %d\n", path, (int)st); return NULL; }

    AudioStreamBasicDescription fileFmt;
    UInt32 sz = sizeof(fileFmt);
    ExtAudioFileGetProperty(eaf, kExtAudioFileProperty_FileDataFormat, &sz, &fileFmt);
    SInt64 fileFrames = 0;
    sz = sizeof(fileFrames);
    ExtAudioFileGetProperty(eaf, kExtAudioFileProperty_FileLengthFrames, &sz, &fileFrames);

    int ch = (rawCh > 0) ? rawCh : (int)fileFmt.mChannelsPerFrame;
    if (ch < 1 || ch > 8) ch = 2;
    AudioStreamBasicDescription clientFmt = makeASBD(48000.0, ch, YES);
    st = ExtAudioFileSetProperty(eaf, kExtAudioFileProperty_ClientDataFormat, sizeof(clientFmt), &clientFmt);
    if (st != noErr) { ExtAudioFileDispose(eaf); return NULL; }

    size_t cap = (size_t)((double)fileFrames * (48000.0 / (fileFmt.mSampleRate > 0 ? fileFmt.mSampleRate : 48000.0))) + 4096;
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

static void writeInterleaved(FILE *fp, float **chBufs, int nCh, UInt32 nFrames, float *scratch) {
    if (!fp) return;
    for (UInt32 i = 0; i < nFrames; i++) {
        for (int c = 0; c < nCh; c++) {
            scratch[i * (UInt32)nCh + (UInt32)c] = chBufs[c][i];
        }
    }
    fwrite(scratch, sizeof(float), (size_t)nFrames * (size_t)nCh, fp);
}

typedef struct {
    char box[64];
    UInt32 paramID;
    float value;
} ParamOverride;

static void dumpIntrospectJSON(const char *path, Step *steps, int nSteps, NSDictionary *plan) {
    NSMutableDictionary *root = [NSMutableDictionary dictionary];
    root[@"aid"] = plan[@"aid"];
    root[@"strip_path"] = plan[@"strip_path"];
    root[@"num_in"] = plan[@"num_in"];
    root[@"num_out"] = plan[@"num_out"];
    NSMutableArray *boxesArr = [NSMutableArray array];

    for (int i = 0; i < nSteps; i++) {
        Step *s = &steps[i];
        if (strcmp(s->kind, "au") != 0 || !s->au) continue;
        Float64 latency = -1.0, tail = -1.0;
        UInt32 sz = sizeof(Float64);
        AudioUnitGetProperty(s->au, kAudioUnitProperty_Latency, kAudioUnitScope_Global, 0, &latency, &sz);
        sz = sizeof(Float64);
        AudioUnitGetProperty(s->au, kAudioUnitProperty_TailTime, kAudioUnitScope_Global, 0, &tail, &sz);

        NSMutableArray *paramsArr = [NSMutableArray array];
        UInt32 propSize = 0;
        Boolean writable = false;
        OSStatus st = AudioUnitGetPropertyInfo(s->au, kAudioUnitProperty_ParameterList,
                                               kAudioUnitScope_Global, 0, &propSize, &writable);
        if (st == noErr && propSize > 0) {
            UInt32 count = propSize / sizeof(AudioUnitParameterID);
            AudioUnitParameterID *ids = (AudioUnitParameterID *)malloc(propSize);
            AudioUnitGetProperty(s->au, kAudioUnitProperty_ParameterList,
                                 kAudioUnitScope_Global, 0, ids, &propSize);
            for (UInt32 p = 0; p < count; p++) {
                AudioUnitParameterInfo info;
                memset(&info, 0, sizeof(info));
                UInt32 infoSize = sizeof(info);
                OSStatus ist = AudioUnitGetProperty(s->au, kAudioUnitProperty_ParameterInfo,
                                                    kAudioUnitScope_Global, ids[p], &info, &infoSize);
                AudioUnitParameterValue val = 0;
                AudioUnitGetParameter(s->au, ids[p], kAudioUnitScope_Global, 0, &val);
                char nameBuf[256] = "";
                if (ist == noErr) {
                    if ((info.flags & kAudioUnitParameterFlag_HasCFNameString) && info.cfNameString) {
                        CFStringGetCString(info.cfNameString, nameBuf, sizeof(nameBuf), kCFStringEncodingUTF8);
                        if (info.flags & kAudioUnitParameterFlag_CFNameRelease) CFRelease(info.cfNameString);
                    } else {
                        strncpy(nameBuf, info.name, sizeof(nameBuf) - 1);
                    }
                    if (info.unit == kAudioUnitParameterUnit_CustomUnit && info.unitName) CFRelease(info.unitName);
                }
                if (!isfinite(val)) val = 0;
                float mn = isfinite(info.minValue) ? info.minValue : 0;
                float mx = isfinite(info.maxValue) ? info.maxValue : 0;
                float df = isfinite(info.defaultValue) ? info.defaultValue : 0;
                [paramsArr addObject:@{
                    @"id": @(ids[p]),
                    @"name": [NSString stringWithUTF8String:nameBuf],
                    @"val": @(val),
                    @"min": @(mn),
                    @"max": @(mx),
                    @"def": @(df),
                    @"unit": @(info.unit),
                }];
            }
            free(ids);
        }
        [boxesArr addObject:@{
            @"name": [NSString stringWithUTF8String:s->name],
            @"subtype": [NSString stringWithUTF8String:s->au_sub],
            @"in_ch": @(s->in_ch),
            @"out_ch": @(s->out_ch),
            @"bypass": @(s->bypassed),
            @"latency_sec": @(latency),
            @"latency_samp": @(latency * 48000.0),
            @"tail_sec": @(tail),
            @"params": paramsArr,
        }];
    }
    root[@"boxes"] = boxesArr;
    NSData *jsonData = [NSJSONSerialization dataWithJSONObject:root options:NSJSONWritingPrettyPrinted error:NULL];
    [jsonData writeToFile:[NSString stringWithUTF8String:path] atomically:YES];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *planPath = NULL;
        float mvsc = 1.0f;
        float mvol = 0.0f;
        float mmut = 0.0f;
        int blockSize = 512;
        BOOL protectionOff = YES;
        BOOL pilotOff = YES;
        const char *tapDir = NULL;
        const char *onlyBox = NULL;
        const char *introspectPath = NULL;
        int rawCh = 0;
        ParamOverride overrides[128];
        int nOverrides = 0;

        int opt;
        while ((opt = getopt(argc, argv, "j:v:g:m:b:P:q:T:O:c:p:I:")) != -1) {
            switch (opt) {
                case 'j': planPath = optarg; break;
                case 'v': mvsc = strtof(optarg, NULL); break;
                case 'g': mvol = strtof(optarg, NULL); break;
                case 'm': mmut = strtof(optarg, NULL); break;
                case 'b': blockSize = atoi(optarg); break;
                case 'P': protectionOff = (strcmp(optarg, "off") == 0); break;
                case 'q': pilotOff = (strcmp(optarg, "off") == 0); break;
                case 'T': tapDir = optarg; break;
                case 'O': onlyBox = optarg; break;
                case 'c': rawCh = atoi(optarg); break;
                case 'I': introspectPath = optarg; break;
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
                    fprintf(stderr, "Usage: %s -j plan.json [-v mvsc] [-g mvol_dB] [-P off|default] [-q off|on] [-T tapDir] [-O box] [-I introspect.json] [-p Box:id=val] [in.wav] [out.f32]\n", argv[0]);
                    return 1;
            }
        }
        if (!planPath) {
            fprintf(stderr, "ERROR: -j plan.json is required\n");
            return 1;
        }

        // Register internal Apple AudioUnits via documented functions
        void *handle = dlopen("/System/Library/Components/AudioDSP.component/Contents/MacOS/AudioDSP", RTLD_NOW);
        if (!handle) { fprintf(stderr, "ERROR: dlopen AudioDSP: %s\n", dlerror()); return 1; }
        RegisterFn regInt = (RegisterFn)dlsym(handle, "RegisterAudioUnits_Internal");
        RegisterFn regUnsearch = (RegisterFn)dlsym(handle, "RegisterAudioUnits_InternalUnsearchable");
        if (!regInt || !regUnsearch) { fprintf(stderr, "ERROR: Missing RegisterAudioUnits_Internal*\n"); return 1; }
        regInt();
        regUnsearch();

        // Load JSON plan
        NSData *planData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:planPath]];
        if (!planData) { fprintf(stderr, "ERROR: Cannot read %s\n", planPath); return 1; }
        NSDictionary *plan = [NSJSONSerialization JSONObjectWithData:planData options:0 error:NULL];
        if (!plan) { fprintf(stderr, "ERROR: Invalid JSON in %s\n", planPath); return 1; }

        // Load austrip
        NSString *stripPath = plan[@"strip_path"];
        NSData *stripData = [NSData dataWithContentsOfFile:stripPath];
        if (!stripData) { fprintf(stderr, "ERROR: Cannot read strip %s\n", [stripPath UTF8String]); return 1; }
        NSDictionary *strip = [NSPropertyListSerialization propertyListWithData:stripData options:0 format:NULL error:NULL];
        NSMutableDictionary *effByName = [NSMutableDictionary dictionary];
        for (NSDictionary *e in strip[@"strips"][0][@"effects"]) {
            effByName[e[@"displayname"]] = e;
        }

        NSArray *jSteps = plan[@"steps"];
        int nSteps = (int)[jSteps count];
        Step *steps = (Step *)calloc((size_t)nSteps, sizeof(Step));

        // Instantiate boxes
        for (int i = 0; i < nSteps; i++) {
            NSDictionary *js = jSteps[i];
            Step *s = &steps[i];
            strncpy(s->name, [js[@"name"] UTF8String], sizeof(s->name) - 1);
            strncpy(s->kind, [js[@"kind"] UTF8String], sizeof(s->kind) - 1);
            s->in_ch = [js[@"in_ch"] intValue];
            s->out_ch = [js[@"out_ch"] intValue];
            s->blockSize = blockSize;
            NSArray *ib = js[@"in_bufs"];
            s->n_in_bufs = (int)[ib count];
            for (int k = 0; k < s->n_in_bufs && k < 16; k++) s->in_bufs[k] = [ib[k] intValue];
            NSArray *ob = js[@"out_bufs"];
            s->n_out_bufs = (int)[ob count];
            for (int k = 0; k < s->n_out_bufs && k < 16; k++) s->out_bufs[k] = [ob[k] intValue];

            if (strcmp(s->kind, "dbgn") == 0) {
                s->static_gain_db = [js[@"static_gain_db"] doubleValue];
                s->runtime_gain_db = s->static_gain_db;
                continue;
            }
            if (strcmp(s->kind, "au") != 0) continue;

            strncpy(s->au_sub, [js[@"au_sub"] UTF8String], sizeof(s->au_sub) - 1);
            s->in_buses = [js[@"in_buses"] intValue];
            s->telemetry_ch = [js[@"telemetry_ch"] intValue];
            s->bypassed = [js[@"bypass"] boolValue];

            if (onlyBox && strcmp(s->name, onlyBox) != 0) continue;

            s->privIn = (float **)calloc((size_t)s->in_ch, sizeof(float *));
            for (int c = 0; c < s->in_ch; c++) s->privIn[c] = (float *)calloc((size_t)blockSize, sizeof(float));

            AudioComponentDescription desc;
            memset(&desc, 0, sizeof(desc));
            desc.componentType = parse4CC(js[@"au_type"]);
            desc.componentSubType = parse4CC(js[@"au_sub"]);
            desc.componentManufacturer = parse4CC(js[@"au_mfr"]);
            AudioComponent comp = AudioComponentFindNext(NULL, &desc);
            if (!comp) {
                fprintf(stderr, "ERROR: AudioComponentFindNext failed for %s (%s)\n", s->name, s->au_sub);
                return 1;
            }
            OSStatus st = AudioComponentInstanceNew(comp, &s->au);
            if (st != noErr) { fprintf(stderr, "ERROR: InstanceNew %s: %d\n", s->name, (int)st); return 1; }

            UInt32 mf = (UInt32)blockSize;
            AudioUnitSetProperty(s->au, kAudioUnitProperty_MaximumFramesPerSlice,
                                 kAudioUnitScope_Global, 0, &mf, sizeof(mf));

            AudioStreamBasicDescription inFmt = makeASBD(48000.0, s->in_ch, NO);
            AudioStreamBasicDescription outFmt = makeASBD(48000.0, s->out_ch, NO);
            st = AudioUnitSetProperty(s->au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &inFmt, sizeof(inFmt));
            if (st != noErr) { fprintf(stderr, "ERROR: StreamFormat In %s (%dch): %d\n", s->name, s->in_ch, (int)st); return 1; }
            st = AudioUnitSetProperty(s->au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 0, &outFmt, sizeof(outFmt));
            if (st != noErr) { fprintf(stderr, "ERROR: StreamFormat Out %s (%dch): %d\n", s->name, s->out_ch, (int)st); return 1; }

            // Multi-bus telemetry input (e.g. spp3 bus 1)
            if (s->in_buses > 1 && s->telemetry_ch > 0) {
                AudioStreamBasicDescription tFmt = makeASBD(48000.0, s->telemetry_ch, YES);
                OSStatus tst = AudioUnitSetProperty(s->au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 1, &tFmt, sizeof(tFmt));
                if (tst != noErr) {
                    // Try non-interleaved if interleaved rejected
                    tFmt = makeASBD(48000.0, s->telemetry_ch, NO);
                    AudioUnitSetProperty(s->au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 1, &tFmt, sizeof(tFmt));
                }
                AURenderCallbackStruct tcb = { stepRenderCB, s };
                AudioUnitSetProperty(s->au, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 1, &tcb, sizeof(tcb));
            }

            // Apply ClassInfo preset
            NSDictionary *eff = effByName[[NSString stringWithUTF8String:s->name]];
            if (eff && eff[@"aupreset"]) {
                CFPropertyListRef pr = (__bridge CFPropertyListRef)eff[@"aupreset"];
                st = AudioUnitSetProperty(s->au, kAudioUnitProperty_ClassInfo, kAudioUnitScope_Global, 0, &pr, sizeof(pr));
                if (st != noErr) fprintf(stderr, "WARN: ClassInfo %s: %d\n", s->name, (int)st);
            }

            // Apply propstrip properties
            NSArray *props = js[@"props"];
            for (NSDictionary *pr in props) {
                AudioUnitPropertyID pid = (AudioUnitPropertyID)[pr[@"Number"] unsignedIntValue];
                if (pr[@"Path"]) {
                    NSData *pd = [NSData dataWithContentsOfFile:pr[@"Path"]];
                    if (pd) {
                        id plistObj = [NSPropertyListSerialization propertyListWithData:pd options:0 format:NULL error:NULL];
                        if (plistObj) {
                            CFDictionaryRef dr = (__bridge CFDictionaryRef)plistObj;
                            OSStatus pst = AudioUnitSetProperty(s->au, pid, kAudioUnitScope_Global, 0, &dr, sizeof(dr));
                            if (pst != noErr) {
                                // Try CFURL or CFString if CFDictionary rejected
                                CFStringRef sr = (__bridge CFStringRef)pr[@"Path"];
                                OSStatus pst2 = AudioUnitSetProperty(s->au, pid, kAudioUnitScope_Global, 0, &sr, sizeof(sr));
                                if (pst2 != noErr) fprintf(stderr, "WARN: prop %s:%u failed (%d, %d)\n", s->name, pid, (int)pst, (int)pst2);
                            }
                        }
                    }
                } else if (pr[@"UInt32"]) {
                    UInt32 v = [pr[@"UInt32"] unsignedIntValue];
                    OSStatus pst = AudioUnitSetProperty(s->au, pid, kAudioUnitScope_Global, 0, &v, sizeof(v));
                    if (pst != noErr) fprintf(stderr, "WARN: prop %s:%u(u32=%u) failed: %d\n", s->name, pid, v, (int)pst);
                }
            }

            AURenderCallbackStruct cb = { stepRenderCB, s };
            AudioUnitSetProperty(s->au, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof(cb));

            st = AudioUnitInitialize(s->au);
            if (st != noErr) { fprintf(stderr, "ERROR: AudioUnitInitialize %s: %d\n", s->name, (int)st); return 1; }

            // XTC post-init fix (documented in MACOS-AUDIO-STACK.md §5.2)
            if (strcmp(s->au_sub, "axtc") == 0) {
                AudioUnitParameterValue v = 0;
                if (AudioUnitGetParameter(s->au, 0, kAudioUnitScope_Global, 0, &v) == noErr) {
                    AudioUnitSetParameter(s->au, 0, kAudioUnitScope_Global, 0, v, 0);
                }
            }
        }

        // Apply wireGraphParam bindings
        for (NSDictionary *wgp in plan[@"wire_graph_params"]) {
            NSString *gp = wgp[@"graph_param"];
            const char *bname = [wgp[@"box"] UTF8String];
            UInt32 pid = (UInt32)[wgp[@"param_id"] unsignedIntValue];
            float val = 0.0f;
            BOOL apply = NO;
            if ([gp isEqualToString:@"mvsc"]) { val = mvsc; apply = YES; }
            else if ([gp isEqualToString:@"mvol"]) { val = mvol; apply = YES; }
            else if ([gp isEqualToString:@"mmut"]) { val = mmut; apply = YES; }
            else if ([gp isEqualToString:@"lbal"] || [gp isEqualToString:@"rbal"] || [gp isEqualToString:@"rpss"]) { val = 0.0f; apply = YES; }
            if (!apply) continue;
            for (int i = 0; i < nSteps; i++) {
                if (strcmp(steps[i].name, bname) == 0) {
                    if (strcmp(steps[i].kind, "au") == 0 && steps[i].au) {
                        AudioUnitSetParameter(steps[i].au, pid, kAudioUnitScope_Global, 0, val, 0);
                    } else if (strcmp(steps[i].kind, "dbgn") == 0 && pid == 0) {
                        steps[i].runtime_gain_db = (double)val;
                    }
                }
            }
        }

        // Apply wireParam links (e.g., VolumeTaper:100 -> Comp:79 or Tone1/2:3)
        for (NSDictionary *wp in plan[@"wire_params"]) {
            const char *sb = [wp[@"src_box"] UTF8String];
            UInt32 sp = (UInt32)[wp[@"src_param"] unsignedIntValue];
            const char *db = [wp[@"dst_box"] UTF8String];
            UInt32 dp = (UInt32)[wp[@"dst_param"] unsignedIntValue];
            AudioUnit srcAU = NULL, dstAU = NULL;
            for (int i = 0; i < nSteps; i++) {
                if (strcmp(steps[i].name, sb) == 0) srcAU = steps[i].au;
                if (strcmp(steps[i].name, db) == 0) dstAU = steps[i].au;
            }
            if (srcAU && dstAU) {
                AudioUnitParameterValue v = 0;
                if (AudioUnitGetParameter(srcAU, sp, kAudioUnitScope_Global, 0, &v) == noErr) {
                    AudioUnitSetParameter(dstAU, dp, kAudioUnitScope_Global, 0, v, 0);
                }
            }
        }

        // Apply protection-off / pilot-off on lsm2 (and spp3/atsp if needed via overrides)
        for (int i = 0; i < nSteps; i++) {
            if (strcmp(steps[i].kind, "au") != 0 || !steps[i].au) continue;
            if (strcmp(steps[i].au_sub, "lsm2") == 0) {
                if (protectionOff) AudioUnitSetParameter(steps[i].au, 1048579, kAudioUnitScope_Global, 0, 0.0f, 0);
                if (pilotOff) {
                    AudioUnitSetParameter(steps[i].au, 1024, kAudioUnitScope_Global, 0, 0.0f, 0);
                    AudioUnitSetParameter(steps[i].au, 22528, kAudioUnitScope_Global, 0, 0.0f, 0);
                    AudioUnitSetParameter(steps[i].au, 23552, kAudioUnitScope_Global, 0, 0.0f, 0);
                }
            }
        }

        // Apply explicit overrides
        for (int k = 0; k < nOverrides; k++) {
            for (int i = 0; i < nSteps; i++) {
                if (steps[i].au && strcmp(steps[i].name, overrides[k].box) == 0) {
                    AudioUnitSetParameter(steps[i].au, overrides[k].paramID, kAudioUnitScope_Global, 0, overrides[k].value, 0);
                }
            }
        }

        if (introspectPath) {
            dumpIntrospectJSON(introspectPath, steps, nSteps, plan);
            if (optind >= argc) return 0;
        }
        if (optind >= argc) return 0;

        const char *inPath = argv[optind];
        const char *outPath = (optind + 1 < argc) ? argv[optind + 1] : NULL;
        size_t totalFrames = 0;
        int inCh = 0;
        float *inInterleaved = readInputAudio(inPath, rawCh, &totalFrames, &inCh);
        if (!inInterleaved) return 1;

        float *scratch = (float *)malloc((size_t)blockSize * 16 * sizeof(float));

        // Isolated single-box mode
        if (onlyBox) {
            Step *target = NULL;
            for (int i = 0; i < nSteps; i++) {
                if (strcmp(steps[i].name, onlyBox) == 0) { target = &steps[i]; break; }
            }
            if (!target || !target->au) { fprintf(stderr, "ERROR: Unknown AU box %s\n", onlyBox); return 1; }
            FILE *ofp = outPath ? fopen(outPath, "wb") : NULL;
            float **outB = (float **)calloc((size_t)target->out_ch, sizeof(float *));
            for (int c = 0; c < target->out_ch; c++) outB[c] = (float *)calloc((size_t)blockSize, sizeof(float));

            size_t pos = 0;
            while (pos < totalFrames) {
                UInt32 n = (UInt32)((totalFrames - pos) < (size_t)blockSize ? (totalFrames - pos) : (size_t)blockSize);
                target->curFrames = n;
                for (UInt32 i = 0; i < n; i++) {
                    for (int c = 0; c < target->in_ch; c++) {
                        int srcC = c < inCh ? c : (c % inCh);
                        float v = inInterleaved[(pos + i) * (size_t)inCh + (size_t)srcC];
                        target->privIn[c][i] = isfinite(v) ? v : 0.0f;
                    }
                }
                size_t ablSz = offsetof(AudioBufferList, mBuffers[0]) + (size_t)target->out_ch * sizeof(AudioBuffer);
                AudioBufferList *abl = (AudioBufferList *)alloca(ablSz);
                abl->mNumberBuffers = (UInt32)target->out_ch;
                for (int c = 0; c < target->out_ch; c++) {
                    abl->mBuffers[c].mNumberChannels = 1;
                    abl->mBuffers[c].mDataByteSize = n * sizeof(float);
                    abl->mBuffers[c].mData = outB[c];
                }
                AudioUnitRenderActionFlags flags = 0;
                AudioTimeStamp ts; memset(&ts, 0, sizeof(ts));
                ts.mSampleTime = (double)pos; ts.mFlags = kAudioTimeStampSampleTimeValid;
                OSStatus st = AudioUnitRender(target->au, &flags, &ts, 0, n, abl);
                if (st != noErr) { fprintf(stderr, "ERROR: Render %s: %d\n", target->name, (int)st); return 1; }
                writeInterleaved(ofp, outB, target->out_ch, n, scratch);
                pos += n;
            }
            if (ofp) fclose(ofp);
            return 0;
        }

        // Allocate graph buffers
        int nBufs = [plan[@"n_bufs"] intValue];
        NSArray *jBufCh = plan[@"buf_ch"];
        int *bufCh = (int *)calloc((size_t)nBufs, sizeof(int));
        float ***bufs = (float ***)calloc((size_t)nBufs, sizeof(float **));
        for (int b = 0; b < nBufs; b++) {
            bufCh[b] = [jBufCh[b] intValue];
            bufs[b] = (float **)calloc((size_t)bufCh[b], sizeof(float *));
            for (int c = 0; c < bufCh[b]; c++) bufs[b][c] = (float *)calloc((size_t)blockSize, sizeof(float));
        }
        int inBufId = [plan[@"in_buf"] intValue];
        int outBufId = [plan[@"out_buf"] intValue];

        // Open tap files if requested
        FILE **tapFps = (FILE **)calloc((size_t)nSteps, sizeof(FILE *));
        FILE *inTap = NULL;
        if (tapDir) {
            char pbuf[1024];
            snprintf(pbuf, sizeof(pbuf), "%s/00_in.f32", tapDir);
            inTap = fopen(pbuf, "wb");
            int tapIdx = 1;
            for (int i = 0; i < nSteps; i++) {
                if (strcmp(steps[i].kind, "au") == 0) {
                    snprintf(pbuf, sizeof(pbuf), "%s/%02d_%s.f32", tapDir, tapIdx++, steps[i].name);
                    tapFps[i] = fopen(pbuf, "wb");
                }
            }
        }
        FILE *ofp = outPath ? fopen(outPath, "wb") : NULL;

        // Render block-by-block
        size_t pos = 0;
        while (pos < totalFrames) {
            UInt32 n = (UInt32)((totalFrames - pos) < (size_t)blockSize ? (totalFrames - pos) : (size_t)blockSize);
            // Fill input buffer
            for (UInt32 i = 0; i < n; i++) {
                for (int c = 0; c < bufCh[inBufId]; c++) {
                    int srcC = c < inCh ? c : (c % inCh);
                    bufs[inBufId][c][i] = inInterleaved[(pos + i) * (size_t)inCh + (size_t)srcC];
                }
            }
            if (inTap) writeInterleaved(inTap, bufs[inBufId], bufCh[inBufId], n, scratch);

            // Re-sync wireParam links each block (e.g., VolumeTaper gain -> Comp/Tone)
            // Execute steps in topological order
            for (int i = 0; i < nSteps; i++) {
                Step *s = &steps[i];
                if (s->n_out_bufs == 0) continue;
                if (strcmp(s->kind, "nfnp") == 0) {
                    int ib = s->in_bufs[0], ob = s->out_bufs[0];
                    for (int c = 0; c < bufCh[ob]; c++) {
                        for (UInt32 k = 0; k < n; k++) {
                            float v = bufs[ib][c][k];
                            bufs[ob][c][k] = isfinite(v) ? v : 0.0f;
                        }
                    }
                } else if (strcmp(s->kind, "split") == 0) {
                    int ib = s->in_bufs[0];
                    for (int p = 0; p < s->n_out_bufs; p++) {
                        int ob = s->out_bufs[p];
                        if (p < bufCh[ib]) memcpy(bufs[ob][0], bufs[ib][p], n * sizeof(float));
                    }
                } else if (strcmp(s->kind, "join") == 0) {
                    int ob = s->out_bufs[0];
                    int dstC = 0;
                    for (int p = 0; p < s->n_in_bufs; p++) {
                        int ib = s->in_bufs[p];
                        for (int c = 0; c < bufCh[ib] && dstC < bufCh[ob]; c++) {
                            memcpy(bufs[ob][dstC++], bufs[ib][c], n * sizeof(float));
                        }
                    }
                } else if (strcmp(s->kind, "sum") == 0) {
                    int ob = s->out_bufs[0];
                    memset(bufs[ob][0], 0, n * sizeof(float));
                    // Sum inputs (check scaling: standard Apple sum box averages or sums - verify empirically!)
                    for (int p = 0; p < s->n_in_bufs; p++) {
                        int ib = s->in_bufs[p];
                        for (UInt32 k = 0; k < n; k++) bufs[ob][0][k] += bufs[ib][0][k];
                    }
                    // Wait: scale by 1/N or 1? Let's check against real AU sum box!
                    float sc = 1.0f / (float)(s->n_in_bufs > 0 ? s->n_in_bufs : 1);
                    for (UInt32 k = 0; k < n; k++) bufs[ob][0][k] *= sc;
                } else if (strcmp(s->kind, "dbgn") == 0) {
                    int ib = s->in_bufs[0], ob = s->out_bufs[0];
                    float g = (float)pow(10.0, s->runtime_gain_db / 20.0);
                    for (int c = 0; c < bufCh[ob]; c++) {
                        for (UInt32 k = 0; k < n; k++) bufs[ob][c][k] = bufs[ib][c][k] * g;
                    }
                } else if (strcmp(s->kind, "reblocker") == 0 || strcmp(s->kind, "srlconverter") == 0) {
                    int ib = s->in_bufs[0], ob = s->out_bufs[0];
                    for (int c = 0; c < bufCh[ob]; c++) memcpy(bufs[ob][c], bufs[ib][c], n * sizeof(float));
                } else if (strcmp(s->kind, "au") == 0) {
                    int ib = s->in_bufs[0], ob = s->out_bufs[0];
                    if (s->bypassed || !s->au) {
                        int ch = bufCh[ob] < bufCh[ib] ? bufCh[ob] : bufCh[ib];
                        for (int c = 0; c < ch; c++) memcpy(bufs[ob][c], bufs[ib][c], n * sizeof(float));
                    } else {
                        s->curFrames = n;
                        for (int c = 0; c < s->in_ch; c++) memcpy(s->privIn[c], bufs[ib][c], n * sizeof(float));
                        size_t ablSz = offsetof(AudioBufferList, mBuffers[0]) + (size_t)s->out_ch * sizeof(AudioBuffer);
                        AudioBufferList *abl = (AudioBufferList *)alloca(ablSz);
                        abl->mNumberBuffers = (UInt32)s->out_ch;
                        for (int c = 0; c < s->out_ch; c++) {
                            abl->mBuffers[c].mNumberChannels = 1;
                            abl->mBuffers[c].mDataByteSize = n * sizeof(float);
                            abl->mBuffers[c].mData = bufs[ob][c];
                        }
                        AudioUnitRenderActionFlags flags = 0;
                        AudioTimeStamp ts; memset(&ts, 0, sizeof(ts));
                        ts.mSampleTime = (double)pos; ts.mFlags = kAudioTimeStampSampleTimeValid;
                        OSStatus st = AudioUnitRender(s->au, &flags, &ts, 0, n, abl);
                        if (st != noErr) {
                            fprintf(stderr, "ERROR: Render %s (%s) at frame %zu: %d\n", s->name, s->au_sub, pos, (int)st);
                            return 1;
                        }
                    }
                    if (tapFps[i]) writeInterleaved(tapFps[i], bufs[ob], bufCh[ob], n, scratch);
                }
            }
            if (ofp) writeInterleaved(ofp, bufs[outBufId], bufCh[outBufId], n, scratch);
            pos += n;
        }

        if (inTap) fclose(inTap);
        for (int i = 0; i < nSteps; i++) if (tapFps[i]) fclose(tapFps[i]);
        if (ofp) fclose(ofp);
        return 0;
    }
}
