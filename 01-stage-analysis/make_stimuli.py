#!/usr/bin/env python3
"""
Generate deterministic 48 kHz stereo float32 WAV stimulus suite for black-box
stage-by-stage DSP identification of AID37 (macOS builtin_speaker_out).
"""
import os
import struct
import subprocess
import numpy as np

SR = 48000
OUT_DIR = "/Users/user/gravity/audio_investigation/stage_analysis/stimuli"
os.makedirs(OUT_DIR, exist_ok=True)


def write_wav_f32(path, data, sr=SR):
    """Write float32 stereo (N, 2) numpy array as IEEE float WAV (format tag 3)."""
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    assert data.ndim == 2 and data.shape[1] in (1, 2, 4)
    n_frames, n_ch = data.shape
    raw = data.tobytes()
    data_size = len(raw)
    # RIFF + fmt (18 bytes) + fact (12 bytes) + data
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 18, 3, n_ch, sr, sr * n_ch * 4, n_ch * 4, 32) + b"\x00\x00"
    fact_chunk = struct.pack("<4sII", b"fact", 4, n_frames)
    data_chunk = struct.pack("<4sI", b"data", data_size) + raw
    riff_size = 4 + len(fmt_chunk) + len(fact_chunk) + len(data_chunk)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE"))
        f.write(fmt_chunk)
        f.write(fact_chunk)
        f.write(data_chunk)


def read_wav_f32(path):
    """Read float32 WAV written by afconvert or write_wav_f32."""
    with open(path, "rb") as f:
        raw = f.read()
    pos = 12
    n_ch = 2
    bits = 32
    fmt_tag = 3
    audio_bytes = b""
    while pos + 8 <= len(raw):
        cid = raw[pos:pos+4]
        csz = struct.unpack("<I", raw[pos+4:pos+8])[0]
        body = raw[pos+8:pos+8+csz]
        if cid == b"fmt ":
            fmt_tag, n_ch, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            audio_bytes = body
            break
        pos += 8 + csz + (csz & 1)
    if fmt_tag == 3 and bits == 32:
        arr = np.frombuffer(audio_bytes, dtype=np.float32).reshape(-1, n_ch)
    elif fmt_tag == 1 and bits == 16:
        arr = (np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0).reshape(-1, n_ch)
    else:
        raise ValueError(f"Unsupported WAV format tag={fmt_tag} bits={bits}")
    return arr.copy()


def db2lin(db):
    return 10.0 ** (db / 20.0)


def make_pink_noise(n_samples, rng):
    """Voss-McCartney / spectral 1/f pink noise normalized to unit RMS."""
    w = rng.standard_normal(n_samples)
    W = np.fft.rfft(w)
    freqs = np.fft.rfftfreq(n_samples, 1.0 / SR)
    scale = np.zeros_like(freqs)
    mask = freqs >= 15.0
    scale[mask] = 1.0 / np.sqrt(freqs[mask])
    p = np.fft.irfft(W * scale, n=n_samples)
    p /= (np.sqrt(np.mean(p ** 2)) + 1e-12)
    return p.astype(np.float32)


def cosine_fade(n, fade_samp):
    env = np.ones(n, dtype=np.float64)
    f = min(fade_samp, n // 2)
    if f > 0:
        r = 0.5 * (1.0 - np.cos(np.pi * np.arange(f) / f))
        env[:f] = r
        env[-f:] = r[::-1]
    return env


def main():
    rng = np.random.default_rng(20261201)

    # 1. Impulse probes (quiet -40 dBFS and loud -6 dBFS)
    for name, amp_db, ch_mode in [
        ("impulse_L_m40.wav", -40.0, "L"),
        ("impulse_R_m40.wav", -40.0, "R"),
        ("impulse_LR_m40.wav", -40.0, "LR"),
        ("impulse_L_m6.wav", -6.0, "L"),
        ("impulse_LR_m6.wav", -6.0, "LR"),
    ]:
        n = 2 * SR
        x = np.zeros((n, 2), dtype=np.float32)
        a = db2lin(amp_db)
        idx = 4800  # 100 ms in
        if ch_mode in ("L", "LR"):
            x[idx, 0] = a
        if ch_mode in ("R", "LR"):
            x[idx, 1] = a
        write_wav_f32(os.path.join(OUT_DIR, name), x)

    # 2. Log-sine sweeps (20 Hz -> 23500 Hz)
    for name, amp_db, ch_mode in [
        ("sweep_m35.wav", -35.0, "LR"),
        ("sweep_m6.wav", -6.0, "LR"),
        ("sweep_L_m35.wav", -35.0, "L"),
    ]:
        t_dur = 5.0
        n_sw = int(t_dur * SR)
        t = np.arange(n_sw) / SR
        f0, f1 = 20.0, 23500.0
        k = np.log(f1 / f0) / t_dur
        phase = 2.0 * np.pi * f0 * (np.exp(k * t) - 1.0) / k
        s = (db2lin(amp_db) * np.sin(phase) * cosine_fade(n_sw, int(0.02 * SR))).astype(np.float32)
        pre = np.zeros(int(0.2 * SR), dtype=np.float32)
        post = np.zeros(int(0.8 * SR), dtype=np.float32)
        sig = np.concatenate([pre, s, post])
        x = np.zeros((len(sig), 2), dtype=np.float32)
        if ch_mode in ("L", "LR"):
            x[:, 0] = sig
        if ch_mode in ("R", "LR"):
            x[:, 1] = sig
        write_wav_f32(os.path.join(OUT_DIR, name), x)

    # 3. Stepped pink noise (-50, -35, -20, -10, -3 dBFS RMS, 3s each)
    levels_db = [-50.0, -35.0, -20.0, -10.0, -3.0]
    step_n = 3 * SR
    segs_uncorr = [np.zeros((SR, 2), dtype=np.float32)]
    segs_mono = [np.zeros((SR, 2), dtype=np.float32)]
    for lv in levels_db:
        pL = make_pink_noise(step_n, rng)
        pR = make_pink_noise(step_n, rng)
        env = cosine_fade(step_n, int(0.01 * SR))
        g = db2lin(lv)
        segs_uncorr.append(np.stack([pL * g * env, pR * g * env], axis=1).astype(np.float32))
        segs_mono.append(np.stack([pL * g * env, pL * g * env], axis=1).astype(np.float32))
    write_wav_f32(os.path.join(OUT_DIR, "stepped_pink.wav"), np.vstack(segs_uncorr))
    write_wav_f32(os.path.join(OUT_DIR, "stepped_pink_mono.wav"), np.vstack(segs_mono))

    # 4. Bass sines (40, 60, 80, 100, 150, 250 Hz at -20 and -6 dBFS peak)
    bass_freqs = [40.0, 60.0, 80.0, 100.0, 150.0, 250.0]
    segs = [np.zeros((int(0.5 * SR), 2), dtype=np.float32)]
    for lv in [-20.0, -6.0]:
        for f in bass_freqs:
            n_b = int(1.5 * SR)
            t = np.arange(n_b) / SR
            s = (db2lin(lv) * np.sin(2.0 * np.pi * f * t) * cosine_fade(n_b, int(0.05 * SR))).astype(np.float32)
            segs.append(np.stack([s, s], axis=1))
            segs.append(np.zeros((int(0.5 * SR), 2), dtype=np.float32))
    write_wav_f32(os.path.join(OUT_DIR, "bass_sines.wav"), np.vstack(segs))

    # 5. Dynamic probe: stepped-level tones at Tone1/Tone2 dynamic freqs + Comp band centers
    dyn_freqs = [100.0, 120.0, 207.0, 400.0, 500.0, 575.0, 611.0, 948.0, 1910.0, 3000.0, 12000.0]
    dyn_levels = [-40.0, -25.0, -15.0, -6.0]
    segs = [np.zeros((int(0.25 * SR), 2), dtype=np.float32)]
    for f in dyn_freqs:
        for lv in dyn_levels:
            n_b = int(0.75 * SR)
            t = np.arange(n_b) / SR
            s = (db2lin(lv) * np.sin(2.0 * np.pi * f * t) * cosine_fade(n_b, int(0.01 * SR))).astype(np.float32)
            segs.append(np.stack([s, s], axis=1))
        segs.append(np.zeros((int(0.25 * SR), 2), dtype=np.float32))
    write_wav_f32(os.path.join(OUT_DIR, "dynamic_probe.wav"), np.vstack(segs))

    # 6. Step transients (for attack/release measurement)
    n_tr = int(6.0 * SR)
    t = np.arange(n_tr) / SR
    env = np.full(n_tr, db2lin(-40.0), dtype=np.float64)
    env[int(1.0*SR):int(2.5*SR)] = db2lin(-6.0)
    env[int(4.0*SR):int(5.0*SR)] = db2lin(-3.0)
    s1k = (env * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    write_wav_f32(os.path.join(OUT_DIR, "step_transients.wav"), np.stack([s1k, s1k], axis=1))

    # 7. Realistic audio 1: Human speech via macOS `say`
    aiff_tmp = os.path.join(OUT_DIR, "_tmp_speech.aiff")
    wav_tmp = os.path.join(OUT_DIR, "_tmp_speech.wav")
    speech_text = (
        "Testing the acoustic digital signal processing pipeline on Apple silicon. "
        "Quiet whispered dynamics alternate with clear resonant vowels and sharp sibilant consonants."
    )
    subprocess.run(["say", "-o", aiff_tmp, speech_text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEF32@48000", "-c", "2", aiff_tmp, wav_tmp], check=True)
    sp = read_wav_f32(wav_tmp)
    # Add subtle stereo ambience (1.5 ms Haas/comb offset on R at -12 dB) so L != R
    sp_st = sp.copy()
    delay = 72
    sp_st[delay:, 1] = 0.85 * sp[delay:, 1] + 0.25 * sp[:-delay, 0]
    # Normalize to -16 dBFS RMS
    rms = np.sqrt(np.mean(sp_st ** 2))
    sp_st = (sp_st * (db2lin(-16.0) / (rms + 1e-12))).astype(np.float32)
    write_wav_f32(os.path.join(OUT_DIR, "speech.wav"), sp_st)
    os.remove(aiff_tmp)
    os.remove(wav_tmp)

    # 8. Realistic audio 2: System sounds montage
    snd_files = ["Glass.aiff", "Hero.aiff", "Submarine.aiff", "Funk.aiff", "Sosumi.aiff", "Ping.aiff", "Basso.aiff", "Blow.aiff"]
    snd_segs = []
    for sf in snd_files:
        src = os.path.join("/System/Library/Sounds", sf)
        if not os.path.exists(src):
            continue
        tmp = os.path.join(OUT_DIR, "_tmp_snd.wav")
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEF32@48000", "-c", "2", src, tmp], check=True)
        arr = read_wav_f32(tmp)
        os.remove(tmp)
        snd_segs.append(arr)
        snd_segs.append(np.zeros((int(0.15 * SR), 2), dtype=np.float32))
    snd_all = np.vstack(snd_segs)
    peak = np.max(np.abs(snd_all))
    snd_all = (snd_all * (db2lin(-3.0) / (peak + 1e-12))).astype(np.float32)
    write_wav_f32(os.path.join(OUT_DIR, "system_sounds.wav"), snd_all)

    # 9. Realistic audio 3: Rich stereo synthesized musical mix (10 s)
    # Sub-bass + bassline + stereo Rhodes chords + drums (kick, snare, hihat) + melody
    dur = 10.0
    n_m = int(dur * SR)
    t = np.arange(n_m) / SR
    mix = np.zeros((n_m, 2), dtype=np.float64)
    # Chord progression: Am7 - Fmaj7 - Cmaj7 - G7 (2.5 s each), louder in second half
    chords = [
        (55.0, [220.0, 261.63, 329.63, 392.00]),
        (43.65, [174.61, 220.0, 261.63, 329.63]),
        (65.41, [261.63, 329.63, 392.00, 493.88]),
        (49.00, [196.0, 246.94, 293.66, 349.23]),
    ]
    for ci, (bf, notes) in enumerate(chords):
        s0 = int(ci * 2.5 * SR)
        s1 = int((ci + 1) * 2.5 * SR)
        tt = np.arange(s1 - s0) / SR
        dyn = 0.45 if ci < 2 else 1.0  # quiet first half, loud second half
        # Bass (sub + 2nd harmonic)
        b_env = np.exp(-tt * 1.2) * (1.0 - np.exp(-tt * 60.0))
        bass = dyn * 0.28 * b_env * (np.sin(2*np.pi*bf*tt) + 0.4*np.sin(2*np.pi*2*bf*tt) + 0.15*np.sin(2*np.pi*3*bf*tt))
        mix[s0:s1, 0] += bass
        mix[s0:s1, 1] += bass
        # Stereo chords with slight panning & vibrato
        c_env = np.exp(-tt * 0.7) * (1.0 - np.exp(-tt * 40.0))
        for ni, nf in enumerate(notes):
            pan = 0.25 + 0.5 * (ni / max(1, len(notes) - 1))
            tone = dyn * 0.10 * c_env * (
                np.sin(2*np.pi*nf*tt + 0.004*np.sin(2*np.pi*5.0*tt))
                + 0.25 * np.sin(2*np.pi*2*nf*tt) * np.exp(-tt * 2.5)
                + 0.08 * np.sin(2*np.pi*3*nf*tt) * np.exp(-tt * 4.0)
            )
            mix[s0:s1, 0] += tone * np.cos(pan * np.pi / 2)
            mix[s0:s1, 1] += tone * np.sin(pan * np.pi / 2)
    # Drums at 120 BPM (0.5 s per beat)
    for beat in range(20):
        b0 = int(beat * 0.5 * SR)
        dyn = 0.45 if beat < 10 else 1.0
        # Kick on beats 0, 2 (even)
        if beat % 2 == 0:
            kn = min(int(0.3 * SR), n_m - b0)
            kt = np.arange(kn) / SR
            f_inst = 48.0 + 110.0 * np.exp(-kt * 35.0)
            ph = 2.0 * np.pi * np.cumsum(f_inst) / SR
            kick = dyn * 0.40 * np.exp(-kt * 10.0) * np.sin(ph)
            mix[b0:b0+kn, 0] += kick
            mix[b0:b0+kn, 1] += kick
        # Snare on odd beats
        else:
            sn = min(int(0.22 * SR), n_m - b0)
            st = np.arange(sn) / SR
            noise = rng.standard_normal(sn)
            snare = dyn * 0.22 * np.exp(-st * 22.0) * (0.6 * noise + 0.4 * np.sin(2*np.pi*185.0*st))
            mix[b0:b0+sn, 0] += snare * 0.95
            mix[b0:b0+sn, 1] += snare * 1.05
        # Hi-hat on eighth notes (high-passed noise)
        for sub in (0.0, 0.25):
            h0 = int((beat * 0.5 + sub) * SR)
            hn = min(int(0.06 * SR), n_m - h0)
            if hn <= 1:
                continue
            ht = np.arange(hn) / SR
            wn = rng.standard_normal(hn)
            hp = np.diff(wn, prepend=0.0)  # crude high-pass emphasizing > 8 kHz
            hh = dyn * 0.08 * np.exp(-ht * 70.0) * hp
            mix[h0:h0+hn, 0] += hh * 0.7
            mix[h0:h0+hn, 1] += hh * 1.3
    # Bright melody notes (stereo panned)
    mel_notes = [880, 784, 659.25, 784, 880, 1046.5, 987.77, 880, 659.25, 587.33,
                 659.25, 784, 880, 1046.5, 1318.5, 1174.66, 1046.5, 987.77, 880, 784]
    for mi, mf in enumerate(mel_notes):
        m0 = int(mi * 0.5 * SR)
        mn = min(int(0.45 * SR), n_m - m0)
        mt = np.arange(mn) / SR
        dyn = 0.5 if mi < 10 else 1.0
        me = np.exp(-mt * 4.0) * (1.0 - np.exp(-mt * 100.0))
        ms = dyn * 0.12 * me * (np.sin(2*np.pi*mf*mt) + 0.3*np.sin(2*np.pi*2*mf*mt) + 0.1*np.sin(2*np.pi*3*mf*mt))
        mix[m0:m0+mn, 0] += ms * 1.15
        mix[m0:m0+mn, 1] += ms * 0.85

    peak = np.max(np.abs(mix))
    mix = (mix * (db2lin(-2.0) / (peak + 1e-12))).astype(np.float32)
    write_wav_f32(os.path.join(OUT_DIR, "music_synth.wav"), mix)

    for fn in sorted(os.listdir(OUT_DIR)):
        p = os.path.join(OUT_DIR, fn)
        arr = read_wav_f32(p)
        rms_db = 20 * np.log10(np.sqrt(np.mean(arr**2)) + 1e-12)
        pk_db = 20 * np.log10(np.max(np.abs(arr)) + 1e-12)
        print(f"  {fn:24s}  {arr.shape[0]/SR:5.2f}s  {arr.shape[1]}ch  RMS={rms_db:6.1f} dBFS  Peak={pk_db:6.1f} dBFS")


if __name__ == "__main__":
    main()
