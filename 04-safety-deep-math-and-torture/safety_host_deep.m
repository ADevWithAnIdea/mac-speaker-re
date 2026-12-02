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
    UInt32 pid;
    float val;
} ParamSet;

typedef struct {
    float **inBufs;    // [nCh][blockSize]
    int nCh;
    UInt32 curFrames;
    float **bus1Bufs;  // optional bus 1
    int bus1Ch;
} RenderCtx;

static OSStatus genericRenderCB(void *inRefCon,
                                AudioUnitRenderActionFlags *ioActionFlags,
                                const AudioTimeStamp *inTimeStamp,
                                UInt32 inBusNumber,
                                UInt32 inNumberFrames,
                                AudioBufferList *ioData) {
    (void)ioActionFlags;
    (void)inTimeStamp;
    RenderCtx *ctx = (RenderCtx *)inRefCon;
    UInt32 n = inNumberFrames;
    float **src = (inBusNumber == 0) ? ctx->inBufs : ctx->bus1Bufs;
    int chLim = (inBusNumber == 0) ? ctx->nCh : ctx->bus1Ch;
    for (UInt32 c = 0; c < ioData->mNumberBuffers; c++) {
        float *dst = (float *)ioData->mBuffers[c].mData;
        if (src && (int)c < chLim && src[c]) {
            UInt32 copyN = n < ctx->curFrames ? n : ctx->curFrames;
            memcpy(dst, src[c], copyN * sizeof(float));
            if (copyN < n) memset(dst + copyN, 0, (n - copyN) * sizeof(float));
        } else {
            memset(dst, 0, n * sizeof(float));
        }
        ioData->mBuffers[c].mDataByteSize = n * sizeof(float);
    }
    return noErr;
}

static AudioStreamBasicDescription makeASBD(double sr, int ch) {
    AudioStreamBasicDescription asbd;
    memset(&asbd, 0, sizeof(asbd));
    asbd.mSampleRate = sr;
    asbd.mFormatID = kAudioFormatLinearPCM;
    asbd.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagIsNonInterleaved;
    asbd.mChannelsPerFrame = (UInt32)ch;
    asbd.mBitsPerChannel = 32;
    asbd.mFramesPerPacket = 1;
    asbd.mBytesPerFrame = sizeof(float);
    asbd.mBytesPerPacket = sizeof(float);
    return asbd;
}

static void probeUnitBuses(const char *label, AudioUnit au) {
    UInt32 inCnt = 0, outCnt = 0, sz = sizeof(UInt32);
    AudioUnitGetProperty(au, kAudioUnitProperty_ElementCount, kAudioUnitScope_Input, 0, &inCnt, &sz);
    sz = sizeof(UInt32);
    AudioUnitGetProperty(au, kAudioUnitProperty_ElementCount, kAudioUnitScope_Output, 0, &outCnt, &sz);
    Float64 lat = -1.0, tail = -1.0;
    sz = sizeof(Float64);
    AudioUnitGetProperty(au, kAudioUnitProperty_Latency, kAudioUnitScope_Global, 0, &lat, &sz);
    sz = sizeof(Float64);
    AudioUnitGetProperty(au, kAudioUnitProperty_TailTime, kAudioUnitScope_Global, 0, &tail, &sz);
    printf("[BUS_PROBE] %s: in_buses=%u out_buses=%u latency=%.6fs (%.1f samp) tail=%.6fs\n",
           label, inCnt, outCnt, lat, lat * 48000.0, tail);
    for (UInt32 b = 0; b < inCnt; b++) {
        AudioStreamBasicDescription fmt;
        memset(&fmt, 0, sizeof(fmt));
        sz = sizeof(fmt);
        OSStatus st = AudioUnitGetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, b, &fmt, &sz);
        printf("  in[%u]: st=%d sr=%.1f ch=%u flags=0x%x bits=%u\n",
               b, (int)st, fmt.mSampleRate, fmt.mChannelsPerFrame, fmt.mFormatFlags, fmt.mBitsPerChannel);
    }
    for (UInt32 b = 0; b < outCnt; b++) {
        AudioStreamBasicDescription fmt;
        memset(&fmt, 0, sizeof(fmt));
        sz = sizeof(fmt);
        OSStatus st = AudioUnitGetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, b, &fmt, &sz);
        printf("  out[%u]: st=%d sr=%.1f ch=%u flags=0x%x bits=%u\n",
               b, (int)st, fmt.mSampleRate, fmt.mChannelsPerFrame, fmt.mFormatFlags, fmt.mBitsPerChannel);
    }
    // Check property 6630 info
    UInt32 p6630sz = 0;
    Boolean p6630w = false;
    OSStatus st6630 = AudioUnitGetPropertyInfo(au, 6630, kAudioUnitScope_Global, 0, &p6630sz, &p6630w);
    printf("  prop 6630: st=%d size=%u writable=%d\n", (int)st6630, p6630sz, (int)p6630w);
}

static void dumpParamsJSON(const char *path, AudioUnit au) {
    UInt32 propSize = 0;
    Boolean writable = false;
    OSStatus st = AudioUnitGetPropertyInfo(au, kAudioUnitProperty_ParameterList,
                                           kAudioUnitScope_Global, 0, &propSize, &writable);
    NSMutableArray *arr = [NSMutableArray array];
    if (st == noErr && propSize > 0) {
        UInt32 count = propSize / sizeof(AudioUnitParameterID);
        AudioUnitParameterID *ids = (AudioUnitParameterID *)malloc(propSize);
        AudioUnitGetProperty(au, kAudioUnitProperty_ParameterList,
                             kAudioUnitScope_Global, 0, ids, &propSize);
        for (UInt32 i = 0; i < count; i++) {
            AudioUnitParameterInfo info;
            memset(&info, 0, sizeof(info));
            UInt32 isz = sizeof(info);
            OSStatus ist = AudioUnitGetProperty(au, kAudioUnitProperty_ParameterInfo,
                                                kAudioUnitScope_Global, ids[i], &info, &isz);
            AudioUnitParameterValue val = 0;
            AudioUnitGetParameter(au, ids[i], kAudioUnitScope_Global, 0, &val);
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
            [arr addObject:@{
                @"id": @(ids[i]),
                @"name": [NSString stringWithUTF8String:nameBuf],
                @"val": @(val),
                @"min": @(isfinite(info.minValue) ? info.minValue : 0),
                @"max": @(isfinite(info.maxValue) ? info.maxValue : 0),
                @"def": @(isfinite(info.defaultValue) ? info.defaultValue : 0),
                @"unit": @(info.unit),
                @"flags": @(info.flags),
            }];
        }
        free(ids);
    }
    NSData *jd = [NSJSONSerialization dataWithJSONObject:arr options:NSJSONWritingPrettyPrinted error:NULL];
    [jd writeToFile:[NSString stringWithUTF8String:path] atomically:YES];
}

typedef struct {
    AudioUnit lsm;
    int prop6630_transfers;
    int prop6630_last_size;
    int prop6630_last_err;
} PropRelayCtx;

static void sysidProp6630Listener(void *inRefCon,
                                  AudioUnit inUnit,
                                  AudioUnitPropertyID inID,
                                  AudioUnitScope inScope,
                                  AudioUnitElement inElement) {
    PropRelayCtx *rc = (PropRelayCtx *)inRefCon;
    UInt32 sz = 0;
    Boolean w = false;
    OSStatus st = AudioUnitGetPropertyInfo(inUnit, inID, inScope, inElement, &sz, &w);
    if (st == noErr && sz > 0) {
        void *buf = malloc(sz);
        st = AudioUnitGetProperty(inUnit, inID, inScope, inElement, buf, &sz);
        if (st == noErr && rc->lsm) {
            OSStatus sst = AudioUnitSetProperty(rc->lsm, inID, inScope, inElement, buf, sz);
            rc->prop6630_transfers++;
            rc->prop6630_last_size = (int)sz;
            rc->prop6630_last_err = (int)sst;
        }
        free(buf);
    }
}

static AudioUnit createUnit(OSType type, OSType sub, OSType mfr) {
    AudioComponentDescription desc = { type, sub, mfr, 0, 0 };
    AudioComponent comp = AudioComponentFindNext(NULL, &desc);
    if (!comp) return NULL;
    AudioUnit au = NULL;
    if (AudioComponentInstanceNew(comp, &au) != noErr) return NULL;
    return au;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *aid = "AID37";
        const char *inPath = NULL;
        const char *outPath = NULL;
        const char *viPath = NULL;     // optional 8-ch interleaved f32 V/I telemetry for SysID
        const char *csvPath = NULL;
        const char *introLsm = NULL;
        const char *introSysid = NULL;
        BOOL probeBuses = NO;
        BOOL pilotOff = YES;
        BOOL useSysID = NO;
        BOOL relayEachBlock = NO;
        int sleepUs = 0;
        int nCh = 0;
        int blockSize = 512;
        ParamSet lsmParams[128]; int nLsmP = 0;
        ParamSet sysParams[128]; int nSysP = 0;
        UInt32 logLsmPids[32]; int nLogLsm = 0;
        UInt32 logSysPids[32]; int nLogSys = 0;
        int logStrideBlocks = 1;

        int opt;
        while ((opt = getopt(argc, argv, "a:i:o:t:L:c:b:q:p:s:r:S:I:J:BYEK:W:")) != -1) {
            switch (opt) {
                case 'a': aid = optarg; break;
                case 'i': inPath = optarg; break;
                case 'o': outPath = optarg; break;
                case 't': viPath = optarg; useSysID = YES; break;
                case 'L': csvPath = optarg; break;
                case 'c': nCh = atoi(optarg); break;
                case 'b': blockSize = atoi(optarg); break;
                case 'q': pilotOff = (strcmp(optarg, "off") == 0); break;
                case 'B': probeBuses = YES; break;
                case 'Y': useSysID = YES; break;
                case 'E': relayEachBlock = YES; break;
                case 'K': logStrideBlocks = atoi(optarg); break;
                case 'W': sleepUs = atoi(optarg); break;
                case 'I': introLsm = optarg; break;
                case 'J': introSysid = optarg; break;
                case 'p': {
                    const char *eq = strchr(optarg, '=');
                    if (eq && nLsmP < 128) {
                        lsmParams[nLsmP].pid = (UInt32)strtoul(optarg, NULL, 10);
                        lsmParams[nLsmP].val = strtof(eq + 1, NULL);
                        nLsmP++;
                    }
                    break;
                }
                case 's': {
                    const char *eq = strchr(optarg, '=');
                    if (eq && nSysP < 128) {
                        sysParams[nSysP].pid = (UInt32)strtoul(optarg, NULL, 10);
                        sysParams[nSysP].val = strtof(eq + 1, NULL);
                        nSysP++;
                    }
                    break;
                }
                case 'r': {
                    char *dup = strdup(optarg);
                    char *tok = strtok(dup, ",");
                    while (tok && nLogLsm < 32) {
                        logLsmPids[nLogLsm++] = (UInt32)strtoul(tok, NULL, 10);
                        tok = strtok(NULL, ",");
                    }
                    free(dup);
                    break;
                }
                case 'S': {
                    char *dup = strdup(optarg);
                    char *tok = strtok(dup, ",");
                    while (tok && nLogSys < 32) {
                        logSysPids[nLogSys++] = (UInt32)strtoul(tok, NULL, 10);
                        tok = strtok(NULL, ",");
                    }
                    free(dup);
                    break;
                }
                default:
                    fprintf(stderr, "Usage: %s -a AID37|AID44 [-c ch] [-i in.f32] [-o out.f32] [-t vi8ch.f32] [-L log.csv] [-q off|on] [-p pid=val] [-s syspid=val] [-r pids] [-S syspids] [-B] [-Y] [-E] [-I lsm.json] [-J sysid.json]\n", argv[0]);
                    return 1;
            }
        }
        if (nCh <= 0) nCh = (strcmp(aid, "AID44") == 0) ? 2 : 4;

        void *handle = dlopen("/System/Library/Components/AudioDSP.component/Contents/MacOS/AudioDSP", RTLD_NOW);
        if (!handle) { fprintf(stderr, "ERROR: dlopen AudioDSP: %s\n", dlerror()); return 1; }
        RegisterFn regInt = (RegisterFn)dlsym(handle, "RegisterAudioUnits_Internal");
        RegisterFn regUnsearch = (RegisterFn)dlsym(handle, "RegisterAudioUnits_InternalUnsearchable");
        if (!regInt || !regUnsearch) { fprintf(stderr, "ERROR: Missing RegisterAudioUnits_Internal*\n"); return 1; }
        regInt();
        regUnsearch();

        NSString *baseDir = [NSString stringWithFormat:@"/System/Library/Audio/Tunings/%s/DSP/Strips", aid];
        NSString *stripPath = [baseDir stringByAppendingPathComponent:@"builtin_speaker_out_general.austrip"];
        NSString *propPath = [baseDir stringByAppendingPathComponent:@"builtin_speaker_out_general.propstrip"];
        NSDictionary *strip = [NSPropertyListSerialization propertyListWithData:[NSData dataWithContentsOfFile:stripPath]
                                                                        options:0 format:NULL error:NULL];
        if (!strip) { fprintf(stderr, "ERROR: Cannot read %s\n", [stripPath UTF8String]); return 1; }
        NSMutableDictionary *effByName = [NSMutableDictionary dictionary];
        for (NSDictionary *e in strip[@"strips"][0][@"effects"]) {
            effByName[e[@"displayname"]] = e;
        }
        NSDictionary *propStrip = [NSPropertyListSerialization propertyListWithData:[NSData dataWithContentsOfFile:propPath]
                                                                            options:0 format:NULL error:NULL];

        // 1. Instantiate speaker protection AU (LSM / SpeakerProtect / SpeakerProtection)
        NSDictionary *lsmEff = effByName[@"LSM"];
        NSString *protName = @"LSM";
        if (!lsmEff && effByName[@"SpeakerProtect"]) { lsmEff = effByName[@"SpeakerProtect"]; protName = @"SpeakerProtect"; }
        if (!lsmEff && effByName[@"SpeakerProtection"]) { lsmEff = effByName[@"SpeakerProtection"]; protName = @"SpeakerProtection"; }
        if (!lsmEff) { fprintf(stderr, "ERROR: No LSM/SpeakerProtect in %s\n", aid); return 1; }
        NSDictionary *uDict = lsmEff[@"unit"];
        OSType uType = uDict[@"type"] ? (OSType)[uDict[@"type"] unsignedIntValue] : 'aufx';
        OSType uSub  = uDict[@"subtype"] ? (OSType)[uDict[@"subtype"] unsignedIntValue] : 'lsm2';
        OSType uMfr  = uDict[@"manufacturer"] ? (OSType)[uDict[@"manufacturer"] unsignedIntValue] : 'appl';
        AudioUnit lsm = createUnit(uType, uSub, uMfr);
        if (!lsm) { fprintf(stderr, "ERROR: Failed to create protection AU %s (0x%x/0x%x/0x%x)\n", [protName UTF8String], (unsigned)uType, (unsigned)uSub, (unsigned)uMfr); return 1; }

        if (probeBuses) probeUnitBuses("PROT (pre-init)", lsm);

        UInt32 maxF = (UInt32)blockSize;
        AudioUnitSetProperty(lsm, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxF, sizeof(maxF));
        AudioStreamBasicDescription lsmFmt = makeASBD(48000.0, nCh);
        OSStatus st;
        st = AudioUnitSetProperty(lsm, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &lsmFmt, sizeof(lsmFmt));
        if (st != noErr) fprintf(stderr, "WARN: LSM set in fmt: %d\n", (int)st);
        st = AudioUnitSetProperty(lsm, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 0, &lsmFmt, sizeof(lsmFmt));
        if (st != noErr) fprintf(stderr, "WARN: LSM set out fmt: %d\n", (int)st);

        // Apply propstrip for protection box
        if (propStrip && propStrip[@"Boxes"]) {
            for (NSDictionary *b in propStrip[@"Boxes"]) {
                if (![b[@"Name"] isEqualToString:protName]) continue;
                for (NSDictionary *pr in b[@"Properties"]) {
                    UInt32 pnum = [pr[@"Number"] unsignedIntValue];
                    if (pr[@"Path"]) {
                        NSData *pd = [NSData dataWithContentsOfFile:pr[@"Path"]];
                        NSDictionary *pdict = [NSPropertyListSerialization propertyListWithData:pd options:0 format:NULL error:NULL];
                        if (pdict) {
                            CFDictionaryRef cf = (__bridge CFDictionaryRef)pdict;
                            AudioUnitSetProperty(lsm, pnum, kAudioUnitScope_Global, 0, &cf, sizeof(cf));
                        }
                    } else if (pr[@"UInt32"] != nil) {
                        UInt32 v = [pr[@"UInt32"] unsignedIntValue];
                        AudioUnitSetProperty(lsm, pnum, kAudioUnitScope_Global, 0, &v, sizeof(v));
                    }
                }
            }
        }

        // Apply ClassInfo preset
        CFPropertyListRef lsmPreset = (__bridge CFPropertyListRef)lsmEff[@"aupreset"];
        st = AudioUnitSetProperty(lsm, kAudioUnitProperty_ClassInfo, kAudioUnitScope_Global, 0, &lsmPreset, sizeof(lsmPreset));
        if (st != noErr) fprintf(stderr, "WARN: LSM ClassInfo: %d\n", (int)st);

        if (pilotOff && uSub == 'lsm2') {
            AudioUnitSetParameter(lsm, 1024, kAudioUnitScope_Global, 0, 0.0f, 0);
            AudioUnitSetParameter(lsm, 22528, kAudioUnitScope_Global, 0, 0.0f, 0);
            AudioUnitSetParameter(lsm, 23552, kAudioUnitScope_Global, 0, 0.0f, 0);
        }
        for (int i = 0; i < nLsmP; i++) {
            OSStatus pst = AudioUnitSetParameter(lsm, lsmParams[i].pid, kAudioUnitScope_Global, 0, lsmParams[i].val, 0);
            if (pst != noErr) fprintf(stderr, "WARN: LSM set param %u=%.4f -> %d\n", lsmParams[i].pid, lsmParams[i].val, (int)pst);
        }

        RenderCtx lsmCtx;
        memset(&lsmCtx, 0, sizeof(lsmCtx));
        lsmCtx.nCh = nCh;
        lsmCtx.inBufs = (float **)calloc((size_t)nCh, sizeof(float *));
        for (int c = 0; c < nCh; c++) lsmCtx.inBufs[c] = (float *)calloc((size_t)blockSize, sizeof(float));
        AURenderCallbackStruct cb = { genericRenderCB, &lsmCtx };
        AudioUnitSetProperty(lsm, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof(cb));

        st = AudioUnitInitialize(lsm);
        if (st != noErr) { fprintf(stderr, "ERROR: LSM Initialize: %d\n", (int)st); return 1; }
        if (probeBuses) probeUnitBuses("LSM (post-init)", lsm);
        if (introLsm) dumpParamsJSON(introLsm, lsm);

        // 2. Optionally instantiate SysID (aufx/lsid/appl)
        AudioUnit sysid = NULL;
        RenderCtx sysCtx;
        memset(&sysCtx, 0, sizeof(sysCtx));
        PropRelayCtx relayCtx = { lsm, 0, 0, 0 };
        int viCh = nCh * 2; // 8 channels for 4ch AID37 (V0,I0,V1,I1,... or V0..3,I0..3 — we will probe!)
        if (useSysID && effByName[@"SysID"]) {
            sysid = createUnit('aufx', 'lsid', 'appl');
            if (!sysid) { fprintf(stderr, "ERROR: Failed to create lsid\n"); return 1; }
            if (probeBuses) probeUnitBuses("SysID (pre-init)", sysid);

            AudioUnitSetProperty(sysid, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxF, sizeof(maxF));
            AudioStreamBasicDescription sysFmt = makeASBD(48000.0, viCh);
            st = AudioUnitSetProperty(sysid, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &sysFmt, sizeof(sysFmt));
            if (st != noErr) fprintf(stderr, "WARN: SysID set in fmt: %d\n", (int)st);
            st = AudioUnitSetProperty(sysid, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 0, &sysFmt, sizeof(sysFmt));
            if (st != noErr) fprintf(stderr, "WARN: SysID set out fmt: %d\n", (int)st);

            CFPropertyListRef sysPreset = (__bridge CFPropertyListRef)effByName[@"SysID"][@"aupreset"];
            st = AudioUnitSetProperty(sysid, kAudioUnitProperty_ClassInfo, kAudioUnitScope_Global, 0, &sysPreset, sizeof(sysPreset));
            if (st != noErr) fprintf(stderr, "WARN: SysID ClassInfo: %d\n", (int)st);

            for (int i = 0; i < nSysP; i++) {
                OSStatus pst = AudioUnitSetParameter(sysid, sysParams[i].pid, kAudioUnitScope_Global, 0, sysParams[i].val, 0);
                if (pst != noErr) fprintf(stderr, "WARN: SysID set param %u=%.4f -> %d\n", sysParams[i].pid, sysParams[i].val, (int)pst);
            }

            sysCtx.nCh = viCh;
            sysCtx.inBufs = (float **)calloc((size_t)viCh, sizeof(float *));
            for (int c = 0; c < viCh; c++) sysCtx.inBufs[c] = (float *)calloc((size_t)blockSize, sizeof(float));
            AURenderCallbackStruct scb = { genericRenderCB, &sysCtx };
            AudioUnitSetProperty(sysid, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &scb, sizeof(scb));

            // Wire property 6630 listener from SysID -> LSM
            OSStatus lst = AudioUnitAddPropertyListener(sysid, 6630, sysidProp6630Listener, &relayCtx);
            if (probeBuses) printf("[PROP_RELAY] AudioUnitAddPropertyListener(SysID, 6630) st=%d\n", (int)lst);

            st = AudioUnitInitialize(sysid);
            if (st != noErr) { fprintf(stderr, "ERROR: SysID Initialize: %d\n", (int)st); return 1; }
            if (probeBuses) probeUnitBuses("SysID (post-init)", sysid);
            if (introSysid) dumpParamsJSON(introSysid, sysid);
        }

        if (!inPath) {
            // Probe/introspect-only mode
            return 0;
        }

        // Read input float32 interleaved file (nCh channels)
        FILE *fin = fopen(inPath, "rb");
        if (!fin) { fprintf(stderr, "ERROR: Cannot open %s\n", inPath); return 1; }
        fseek(fin, 0, SEEK_END);
        long fbytes = ftell(fin);
        fseek(fin, 0, SEEK_SET);
        size_t totalFrames = ((size_t)fbytes / sizeof(float)) / (size_t)nCh;
        float *inData = (float *)malloc(totalFrames * (size_t)nCh * sizeof(float));
        fread(inData, sizeof(float), totalFrames * (size_t)nCh, fin);
        fclose(fin);

        float *viData = NULL;
        size_t viFrames = 0;
        if (viPath && sysid) {
            FILE *fvi = fopen(viPath, "rb");
            if (!fvi) { fprintf(stderr, "ERROR: Cannot open %s\n", viPath); return 1; }
            fseek(fvi, 0, SEEK_END);
            long vbytes = ftell(fvi);
            fseek(fvi, 0, SEEK_SET);
            viFrames = ((size_t)vbytes / sizeof(float)) / (size_t)viCh;
            viData = (float *)malloc(viFrames * (size_t)viCh * sizeof(float));
            fread(viData, sizeof(float), viFrames * (size_t)viCh, fvi);
            fclose(fvi);
        }

        FILE *fout = outPath ? fopen(outPath, "wb") : NULL;
        FILE *fcsv = csvPath ? fopen(csvPath, "w") : NULL;
        if (fcsv) {
            fprintf(fcsv, "block,time_s");
            for (int c = 0; c < nCh; c++) fprintf(fcsv, ",in_rms_%d,out_rms_%d,gain_db_%d", c, c, c);
            fprintf(fcsv, ",lsm_model_pwr,lsm_health,lsm_amp_in_pwr");
            for (int k = 0; k < nLogLsm; k++) fprintf(fcsv, ",lsm_p%u", logLsmPids[k]);
            if (sysid) {
                fprintf(fcsv, ",sysid_meas_pwr,prop6630_cnt");
                for (int k = 0; k < nLogSys; k++) fprintf(fcsv, ",sys_p%u", logSysPids[k]);
            }
            fprintf(fcsv, "\n");
        }

        // Allocate output ABLs
        AudioBufferList *lsmABL = (AudioBufferList *)calloc(1, sizeof(AudioBufferList) + (size_t)nCh * sizeof(AudioBuffer));
        float **lsmOut = (float **)calloc((size_t)nCh, sizeof(float *));
        for (int c = 0; c < nCh; c++) lsmOut[c] = (float *)calloc((size_t)blockSize, sizeof(float));

        AudioBufferList *sysABL = NULL;
        float **sysOut = NULL;
        if (sysid) {
            sysABL = (AudioBufferList *)calloc(1, sizeof(AudioBufferList) + (size_t)viCh * sizeof(AudioBuffer));
            sysOut = (float **)calloc((size_t)viCh, sizeof(float *));
            for (int c = 0; c < viCh; c++) sysOut[c] = (float *)calloc((size_t)blockSize, sizeof(float));
        }

        float *outInterleaved = (float *)calloc((size_t)blockSize * (size_t)nCh, sizeof(float));

        size_t pos = 0;
        int blk = 0;
        unsigned char prev6630[4096];
        UInt32 prev6630Sz = 0;
        int prop6630Changes = 0;
        if (sysid) {
            UInt32 sz = sizeof(prev6630);
            if (AudioUnitGetProperty(sysid, 6630, kAudioUnitScope_Global, 0, prev6630, &sz) == noErr) {
                prev6630Sz = sz;
            }
        }
        while (pos < totalFrames) {
            UInt32 nF = (UInt32)((totalFrames - pos) < (size_t)blockSize ? (totalFrames - pos) : (size_t)blockSize);
            // Deinterleave audio
            for (UInt32 i = 0; i < nF; i++) {
                for (int c = 0; c < nCh; c++) {
                    lsmCtx.inBufs[c][i] = inData[(pos + i) * (size_t)nCh + (size_t)c];
                }
            }
            lsmCtx.curFrames = nF;

            // Optional SysID render FIRST (with V/I telemetry for this block)
            if (sysid) {
                for (UInt32 i = 0; i < nF; i++) {
                    for (int c = 0; c < viCh; c++) {
                        if (viData && (pos + i) < viFrames) {
                            sysCtx.inBufs[c][i] = viData[(pos + i) * (size_t)viCh + (size_t)c];
                        } else {
                            sysCtx.inBufs[c][i] = 0.0f;
                        }
                    }
                }
                sysCtx.curFrames = nF;
                sysABL->mNumberBuffers = (UInt32)viCh;
                for (int c = 0; c < viCh; c++) {
                    sysABL->mBuffers[c].mNumberChannels = 1;
                    sysABL->mBuffers[c].mDataByteSize = nF * sizeof(float);
                    sysABL->mBuffers[c].mData = sysOut[c];
                }
                AudioTimeStamp ts;
                memset(&ts, 0, sizeof(ts));
                ts.mSampleTime = (Float64)pos;
                ts.mFlags = kAudioTimeStampSampleTimeValid;
                AudioUnitRenderActionFlags flags = 0;
                OSStatus rst = AudioUnitRender(sysid, &flags, &ts, 0, nF, sysABL);
                if (rst != noErr) fprintf(stderr, "WARN: SysID Render blk %d: %d\n", blk, (int)rst);

                if (relayEachBlock) {
                    sysidProp6630Listener(&relayCtx, sysid, 6630, kAudioUnitScope_Global, 0);
                }
                if (prev6630Sz > 0) {
                    unsigned char cur6630[4096];
                    UInt32 sz = sizeof(cur6630);
                    if (AudioUnitGetProperty(sysid, 6630, kAudioUnitScope_Global, 0, cur6630, &sz) == noErr) {
                        if (sz != prev6630Sz || memcmp(cur6630, prev6630, sz) != 0) {
                            prop6630Changes++;
                            memcpy(prev6630, cur6630, sz);
                            prev6630Sz = sz;
                        }
                    }
                }
                if (sleepUs > 0) usleep((useconds_t)sleepUs);
            }

            // Render LSM
            lsmABL->mNumberBuffers = (UInt32)nCh;
            for (int c = 0; c < nCh; c++) {
                lsmABL->mBuffers[c].mNumberChannels = 1;
                lsmABL->mBuffers[c].mDataByteSize = nF * sizeof(float);
                lsmABL->mBuffers[c].mData = lsmOut[c];
            }
            AudioTimeStamp ts;
            memset(&ts, 0, sizeof(ts));
            ts.mSampleTime = (Float64)pos;
            ts.mFlags = kAudioTimeStampSampleTimeValid;
            AudioUnitRenderActionFlags flags = 0;
            OSStatus rst = AudioUnitRender(lsm, &flags, &ts, 0, nF, lsmABL);
            if (rst != noErr) { fprintf(stderr, "ERROR: LSM Render blk %d: %d\n", blk, (int)rst); break; }

            if (fout) {
                for (UInt32 i = 0; i < nF; i++) {
                    for (int c = 0; c < nCh; c++) {
                        outInterleaved[i * (UInt32)nCh + (UInt32)c] = lsmOut[c][i];
                    }
                }
                fwrite(outInterleaved, sizeof(float), (size_t)nF * (size_t)nCh, fout);
            }

            if (fcsv && (blk % logStrideBlocks == 0)) {
                double t_s = (double)pos / 48000.0;
                fprintf(fcsv, "%d,%.6f", blk, t_s);
                for (int c = 0; c < nCh; c++) {
                    double s_in = 0.0, s_out = 0.0;
                    for (UInt32 i = 0; i < nF; i++) {
                        double xi = lsmCtx.inBufs[c][i];
                        double xo = lsmOut[c][i];
                        s_in += xi * xi;
                        s_out += xo * xo;
                    }
                    double ri = sqrt(s_in / nF);
                    double ro = sqrt(s_out / nF);
                    double gdb = (ri > 1e-9 && ro > 1e-12) ? 20.0 * log10(ro / ri) : -120.0;
                    fprintf(fcsv, ",%.7g,%.7g,%.4f", ri, ro, gdb);
                }
                AudioUnitParameterValue mpwr = 0, hlth = 0, apwr = 0;
                AudioUnitGetParameter(lsm, 1073741824, kAudioUnitScope_Global, 0, &mpwr);
                AudioUnitGetParameter(lsm, 1073741825, kAudioUnitScope_Global, 0, &hlth);
                AudioUnitGetParameter(lsm, 1073741826, kAudioUnitScope_Global, 0, &apwr);
                fprintf(fcsv, ",%.6g,%.6g,%.6g", mpwr, hlth, apwr);
                for (int k = 0; k < nLogLsm; k++) {
                    AudioUnitParameterValue v = 0;
                    AudioUnitGetParameter(lsm, logLsmPids[k], kAudioUnitScope_Global, 0, &v);
                    fprintf(fcsv, ",%.7g", v);
                }
                if (sysid) {
                    AudioUnitParameterValue spwr = 0;
                    AudioUnitGetParameter(sysid, 1073741824, kAudioUnitScope_Global, 0, &spwr);
                    fprintf(fcsv, ",%.6g,%d", spwr, relayCtx.prop6630_transfers);
                    for (int k = 0; k < nLogSys; k++) {
                        AudioUnitParameterValue v = 0;
                        AudioUnitGetParameter(sysid, logSysPids[k], kAudioUnitScope_Global, 0, &v);
                        fprintf(fcsv, ",%.7g", v);
                    }
                }
                fprintf(fcsv, "\n");
            }

            pos += nF;
            blk++;
        }

        if (fout) fclose(fout);
        if (fcsv) fclose(fcsv);
        if (sysid) {
            fprintf(stderr, "[DONE] %s blocks=%d prop6630_transfers=%d prop6630_changes=%d last_size=%d last_err=%d\n",
                    aid, blk, relayCtx.prop6630_transfers, prop6630Changes, relayCtx.prop6630_last_size, relayCtx.prop6630_last_err);
        }
        return 0;
    }
}
