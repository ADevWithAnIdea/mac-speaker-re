#!/usr/bin/env python3
"""Download and prepare a large, diverse real-audio test corpus (48 kHz stereo float32)
from EBU SQAM (lossless broadcast recordings) + Internet Archive (CC/PD music & speech)."""
import json
import os
import subprocess
import urllib.parse
import urllib.request
import numpy as np

BASE = "/Users/user/gravity/audio_investigation/real_corpus"
RAW = os.path.join(BASE, "raw")
PCM = os.path.join(BASE, "f32_48k")
os.makedirs(RAW, exist_ok=True)
os.makedirs(PCM, exist_ok=True)

SR = 48000
CLIP_SEC = 20  # 20 seconds of active real audio per track -> ~7+ minutes across ~20+ tracks
CLIP_FRAMES = SR * CLIP_SEC


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "beatdropd-parity-corpus/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def download_file(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 10_000:
        return True
    req = urllib.request.Request(url, headers={"User-Agent": "beatdropd-parity-corpus/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            data = r.read()
        if len(data) < 10_000:
            return False
        with open(dest, "wb") as f:
            f.write(data)
        return True
    except Exception as e:
        print(f"  download failed {url}: {e}")
        return False


def gather_sqam_urls():
    """Find EBU SQAM lossless tracks from pardeyke/amaf or archive.org."""
    items = []
    # Check GitHub pardeyke/amaf default branch
    try:
        repo = fetch_json("https://api.github.com/repos/pardeyke/amaf")
        branch = repo.get("default_branch", "main")
        tree = fetch_json(f"https://api.github.com/repos/pardeyke/amaf/git/trees/{branch}?recursive=1")
        flacs = [t["path"] for t in tree.get("tree", []) if t["path"].lower().endswith((".flac", ".wav"))]
        print(f"Found {len(flacs)} audio files in pardeyke/amaf ({branch})")
        # Pick a representative spread across the 70 SQAM tracks
        want_prefixes = [
            "08", "16", "27", "32", "35", "39", "40", "42",
            "44", "49", "50", "51", "54", "60", "65", "69", "70"
        ]
        for p in flacs:
            bn = os.path.basename(p)
            if any(bn.startswith(pre) for pre in want_prefixes):
                raw_url = f"https://raw.githubusercontent.com/pardeyke/amaf/{branch}/{urllib.parse.quote(p)}"
                items.append(("sqam", bn, raw_url))
    except Exception as e:
        print(f"amaf lookup failed: {e}")
    return items


def gather_archive_urls():
    """Pick diverse real music & speech tracks from Internet Archive."""
    queries = [
        ("electronic_techno", 'collection:netlabels AND (subject:techno OR subject:house OR subject:electronic) AND format:"VBR MP3"'),
        ("electronic_dub_bass", 'collection:netlabels AND (subject:dub OR subject:bass OR subject:drum AND subject:bass) AND format:"VBR MP3"'),
        ("rock_indie", 'collection:netlabels AND (subject:rock OR subject:indie) AND format:"VBR MP3"'),
        ("jazz_fusion", 'collection:netlabels AND subject:jazz AND format:"VBR MP3"'),
        ("hiphop_beats", 'collection:netlabels AND (subject:hip-hop OR subject:beats OR subject:hiphop) AND format:"VBR MP3"'),
        ("classical_piano_orch", 'collection:netlabels AND subject:classical AND format:"VBR MP3"'),
        ("acoustic_folk", 'collection:netlabels AND (subject:acoustic OR subject:folk) AND format:"VBR MP3"'),
        ("speech_librivox", 'collection:librivoxaudio AND language:eng AND format:"64Kbps MP3"'),
        ("ambient_cinema", 'collection:netlabels AND subject:ambient AND format:"VBR MP3"'),
    ]
    picked = []
    for genre, q in queries:
        url = (
            "https://archive.org/advancedsearch.php?q="
            + urllib.parse.quote(q)
            + "&fl[]=identifier&fl[]=title&rows=6&output=json"
        )
        try:
            docs = fetch_json(url)["response"]["docs"]
        except Exception as e:
            print(f"archive search failed for {genre}: {e}")
            continue
        got_for_genre = 0
        for d in docs:
            if got_for_genre >= 2:
                break
            ident = d["identifier"]
            try:
                meta = fetch_json(f"https://archive.org/metadata/{ident}/files")
                files = meta.get("result", [])
            except Exception:
                continue
            # Prefer reasonable-size MP3/FLAC (1 MB - 15 MB)
            cand = None
            for f in files:
                name = f.get("name", "")
                sz = int(f.get("size", 0) or 0)
                low = name.lower()
                if (low.endswith(".mp3") or low.endswith(".flac")) and 800_000 <= sz <= 14_000_000:
                    cand = (name, sz)
                    break
            if cand:
                fname, sz = cand
                dl = f"https://archive.org/download/{ident}/{urllib.parse.quote(fname)}"
                safe_name = f"{genre}_{got_for_genre+1}_{ident[:24]}_{os.path.basename(fname)}"
                safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in safe_name)
                picked.append((genre, safe_name, dl))
                got_for_genre += 1
    return picked


def decode_to_f32_48k(src_path, dst_f32):
    tmp_wav = dst_f32 + ".tmp.wav"
    # Decode with macOS afconvert -> 48 kHz stereo 32-bit float little-endian WAV
    cmd = [
        "/usr/bin/afconvert",
        "-f", "WAVE",
        "-d", "LEF32@48000",
        "-c", "2",
        src_path,
        tmp_wav,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(tmp_wav):
        print(f"  afconvert failed for {src_path}: {r.stderr.strip()}")
        return None
    try:
        # Parse WAV 'data' chunk
        with open(tmp_wav, "rb") as f:
            raw = f.read()
        idx = raw.find(b"data")
        if idx < 0:
            return None
        dlen = int.from_bytes(raw[idx + 4 : idx + 8], "little")
        audio = np.frombuffer(raw[idx + 8 : idx + 8 + dlen], dtype="<f4").reshape(-1, 2).copy()
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)

    if len(audio) < SR * 5:
        return None

    # Pick the most energetic 20s window (or full track if <= 20s) so we avoid dead intros!
    if len(audio) > CLIP_FRAMES:
        # Step by 1s windows to pick a lively active section (skip very start intro)
        step = SR
        best_start = min(SR * 10, len(audio) - CLIP_FRAMES)
        best_e = -1.0
        for st in range(0, len(audio) - CLIP_FRAMES + 1, step * 4):
            seg = audio[st : st + CLIP_FRAMES]
            e = float(np.mean(seg * seg))
            if e > best_e:
                best_e = e
                best_start = st
        audio = audio[best_start : best_start + CLIP_FRAMES]

    # Sanitize non-finite just in case
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0).astype("<f4")
    audio.tofile(dst_f32)
    rms_db = float(10.0 * np.log10(np.mean(audio.astype(np.float64) ** 2) + 1e-12))
    pk_db = float(20.0 * np.log10(np.max(np.abs(audio)) + 1e-12))
    return {
        "frames": int(len(audio)),
        "duration_s": round(len(audio) / SR, 2),
        "rms_dbfs": round(rms_db, 2),
        "peak_dbfs": round(pk_db, 2),
    }


def main():
    candidates = gather_sqam_urls() + gather_archive_urls()
    print(f"Total candidates discovered: {len(candidates)}")
    manifest = []
    for idx, (genre, fname, url) in enumerate(candidates):
        raw_path = os.path.join(RAW, fname)
        stem = os.path.splitext(fname)[0]
        f32_path = os.path.join(PCM, f"{idx:02d}_{stem}.f32")
        print(f"[{idx+1}/{len(candidates)}] {genre}: {fname}")
        if not download_file(url, raw_path):
            continue
        info = decode_to_f32_48k(raw_path, f32_path)
        if not info:
            continue
        entry = {
            "id": f"{idx:02d}_{stem}",
            "genre": genre,
            "source_url": url,
            "f32_path": f32_path,
            **info,
        }
        manifest.append(entry)
        print(f"  -> OK ({info['duration_s']}s, rms={info['rms_dbfs']} dBFS, peak={info['peak_dbfs']} dBFS)")

    mpath = os.path.join(BASE, "corpus_manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    tot_s = sum(m["duration_s"] for m in manifest)
    print(f"\nDONE! Saved {len(manifest)} real-audio tracks ({tot_s:.1f} s total) -> {mpath}")


if __name__ == "__main__":
    main()
