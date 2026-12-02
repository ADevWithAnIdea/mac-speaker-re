#!/usr/bin/env python3
"""
Run the full black-box capture matrix using ./host and log all exact commands.
"""
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

BASE = "/Users/user/gravity/audio_investigation/stage_analysis"
HOST = os.path.join(BASE, "host")
STIM = os.path.join(BASE, "stimuli")
CAP = os.path.join(BASE, "captures")
ISO = os.path.join(BASE, "isolated")
os.makedirs(CAP, exist_ok=True)
os.makedirs(ISO, exist_ok=True)

CMD_LOG = []


def run_cmd(cmd):
    CMD_LOG.append(" ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}")
    return cmd


def main():
    t0 = time.time()
    jobs = []

    # 1. Full pipeline captures across volumes (protection off, pilot off)
    # Key probes & realistic audio at all 4 volumes: 0.25, 0.5, 0.75, 1.0
    all_vol_stims = [
        "impulse_L_m40.wav",
        "impulse_R_m40.wav",
        "impulse_LR_m40.wav",
        "impulse_L_m6.wav",
        "impulse_LR_m6.wav",
        "sweep_m35.wav",
        "sweep_m6.wav",
        "sweep_L_m35.wav",
        "stepped_pink.wav",
        "bass_sines.wav",
        "dynamic_probe.wav",
        "step_transients.wav",
        "speech.wav",
        "system_sounds.wav",
        "music_synth.wav",
    ]
    for stim in all_vol_stims:
        stem = os.path.splitext(stim)[0]
        vols = [0.25, 0.5, 0.75, 1.0] if stem in (
            "impulse_L_m40", "impulse_LR_m40", "sweep_m35", "stepped_pink",
            "dynamic_probe", "speech", "system_sounds", "music_synth"
        ) else [0.5, 1.0]
        for v in vols:
            vtag = f"v{int(round(v*100)):03d}"
            tdir = os.path.join(CAP, f"{stem}_{vtag}_Poff")
            os.makedirs(tdir, exist_ok=True)
            jobs.append([
                HOST, "-v", f"{v:.4g}", "-P", "off", "-q", "off",
                "-T", tdir, os.path.join(STIM, stim)
            ])

    # 2. Second pass with protection=default (pilot off) on realistic clips + stepped_pink + sweep_m6
    for stim in ["stepped_pink.wav", "sweep_m6.wav", "speech.wav", "system_sounds.wav", "music_synth.wav"]:
        stem = os.path.splitext(stim)[0]
        for v in [0.5, 1.0]:
            vtag = f"v{int(round(v*100)):03d}"
            tdir = os.path.join(CAP, f"{stem}_{vtag}_Pdef")
            os.makedirs(tdir, exist_ok=True)
            jobs.append([
                HOST, "-v", f"{v:.4g}", "-P", "default", "-q", "off",
                "-T", tdir, os.path.join(STIM, stim)
            ])

    # 3. Isolated single-box captures on clean probes for exact system identification
    # Every box on quiet impulse_L_m40, impulse_R_m40, impulse_LR_m40, impulse_LR_m6
    all_boxes = [
        "Norm", "VirtBass", "Tone1", "XTC", "Tone2",
        "AUVolumeTaper", "Comp", "Tone3", "ControlFreakLF", "ControlFreakHF", "LSM"
    ]
    for box in all_boxes:
        for stim in ["impulse_L_m40.wav", "impulse_R_m40.wav", "impulse_LR_m40.wav", "impulse_LR_m6.wav"]:
            stem = os.path.splitext(stim)[0]
            out_f = os.path.join(ISO, f"{box}__{stem}_v100.f32")
            jobs.append([HOST, "-O", box, "-v", "1.0", "-P", "off", "-q", "off",
                         os.path.join(STIM, stim), out_f])

    # Volume-dependent boxes at mvsc = 0.0, 0.1, ..., 1.0 on impulse_LR_m40
    for box in ["Tone1", "Tone2", "Tone3", "AUVolumeTaper"]:
        for vi in range(11):
            v = vi / 10.0
            vtag = f"v{vi*10:03d}"
            out_f = os.path.join(ISO, f"{box}__impulse_LR_m40_{vtag}.f32")
            jobs.append([HOST, "-O", box, "-v", f"{v:.2f}", "-P", "off", "-q", "off",
                         os.path.join(STIM, "impulse_LR_m40.wav"), out_f])

    # Exact 17-point taper grid for AUVolumeTaper (i/16 for i=0..16)
    for i in range(17):
        v = i / 16.0
        out_f = os.path.join(ISO, f"AUVolumeTaper__grid_{i:02d}.f32")
        jobs.append([HOST, "-O", "AUVolumeTaper", "-v", f"{v:.8f}", "-P", "off", "-q", "off",
                     os.path.join(STIM, "impulse_LR_m40.wav"), out_f])

    # Isolated nonlinear boxes on analytical probes
    for box in ["Norm", "VirtBass", "Tone1", "Tone2", "Comp", "ControlFreakLF", "ControlFreakHF", "LSM"]:
        for stim in ["stepped_pink.wav", "stepped_pink_mono.wav", "bass_sines.wav", "dynamic_probe.wav", "step_transients.wav", "sweep_m35.wav", "sweep_m6.wav"]:
            stem = os.path.splitext(stim)[0]
            out_f = os.path.join(ISO, f"{box}__{stem}_v100.f32")
            jobs.append([HOST, "-O", box, "-v", "1.0", "-P", "off", "-q", "off",
                         os.path.join(STIM, stim), out_f])

    # Tone1 & Tone2 isolated on dynamic_probe at v=0.25, 0.5, 0.75, 1.0
    for box in ["Tone1", "Tone2"]:
        for v in [0.25, 0.5, 0.75, 1.0]:
            vtag = f"v{int(round(v*100)):03d}"
            out_f = os.path.join(ISO, f"{box}__dynamic_probe_{vtag}.f32")
            jobs.append([HOST, "-O", box, "-v", f"{v:.2f}", "-P", "off", "-q", "off",
                         os.path.join(STIM, "dynamic_probe.wav"), out_f])

    # LSM protection=default isolated on stepped_pink & sweep_m6
    for stim in ["stepped_pink.wav", "sweep_m6.wav"]:
        stem = os.path.splitext(stim)[0]
        out_f = os.path.join(ISO, f"LSM_Pdef__{stem}_v100.f32")
        jobs.append([HOST, "-O", "LSM", "-v", "1.0", "-P", "default", "-q", "off",
                     os.path.join(STIM, stim), out_f])

    print(f"Launching {len(jobs)} capture jobs across 4 threads...")
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(run_cmd, jobs))

    with open(os.path.join(BASE, "capture_commands.log"), "w") as f:
        for line in CMD_LOG:
            f.write(line + "\n")

    elapsed = time.time() - t0
    print(f"Completed {len(jobs)} jobs in {elapsed:.1f}s. Commands logged to capture_commands.log.")


if __name__ == "__main__":
    main()
