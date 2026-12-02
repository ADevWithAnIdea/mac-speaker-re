#!/usr/bin/env python3
"""
Build a compact (~250-450 MB), richly diverse ~110+ track real-audio source library
under /Users/user/gravity/audio_investigation/massive_corpus/raw/ by:
  1. Symlinking the existing 34 unique real_corpus/raw tracks (17 SQAM + 17 Archive)
  2. Downloading ALL remaining lossless EBU SQAM tracks from pardeyke/amaf (71 total)
  3. Downloading ~35-45 additional diverse Internet Archive tracks across:
     heavy_metal, hiphop_rap, edm_trap_subbass, solo_vocals, podcast_speech,
     acoustic_jazz, classical_orchestra, movie_sfx_foley, funk_soul, percussion_drums.
Verifies every single file decodes cleanly via /usr/bin/afconvert to 48 kHz stereo float32
without keeping uncompressed multi-GB PCM files permanently on disk!
"""
import concurrent.futures
import hashlib
import json
import os
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import numpy as np

EXISTING_RAW = "/Users/user/gravity/audio_investigation/real_corpus/raw"
BASE = "/Users/user/gravity/audio_investigation/massive_corpus"
RAW = os.path.join(BASE, "raw")
os.makedirs(RAW, exist_ok=True)
SR = 48000

# EBU SQAM track metadata (standard 1..70 descriptions for fine-grained genre tagging)
SQAM_CATEGORIES = {
    range(1, 8): "sqam_test_signals",
    range(8, 25): "sqam_solo_instruments",
    range(25, 44): "sqam_orchestral_chamber",
    range(44, 55): "sqam_vocals_speech",
    range(55, 72): "sqam_pop_jazz_music",
}


def sqam_genre(bn):
    num_str = "".join(c for c in bn.split(".")[0] if c.isdigit())
    try:
        n = int(num_str[:2])
    except Exception:
        return "sqam_other"
    for rng, cat in SQAM_CATEGORIES.items():
        if n in rng:
            return cat
    return "sqam_other"


def fetch_json(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "beatdropd-massive-corpus/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def download_file(url, dest, timeout=45):
    if os.path.exists(dest) and os.path.getsize(dest) > 10_000:
        return True
    req = urllib.request.Request(url, headers={"User-Agent": "beatdropd-massive-corpus/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        if len(data) < 10_000:
            return False
        tmp = dest + ".part"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)
        return True
    except Exception as e:
        print(f"  [DL FAIL] {os.path.basename(dest)}: {e}", flush=True)
        return False


def probe_audio(src_path):
    """Verify afconvert decodes src_path to 48kHz stereo f32 and compute duration/RMS/peak."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = tf.name
    try:
        cmd = [
            "/usr/bin/afconvert",
            "-f", "WAVE",
            "-d", "LEF32@48000",
            "-c", "2",
            src_path,
            tmp_wav,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if r.returncode != 0 or not os.path.exists(tmp_wav):
            return None
        with open(tmp_wav, "rb") as f:
            raw = f.read()
        idx = raw.find(b"data")
        if idx < 0:
            return None
        dlen = int.from_bytes(raw[idx + 4 : idx + 8], "little")
        audio = np.frombuffer(raw[idx + 8 : idx + 8 + dlen], dtype="<f4").reshape(-1, 2)
        if len(audio) < SR * 2:
            return None
        # Compute stats on finite samples
        a64 = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float64)
        rms_db = float(10.0 * np.log10(np.mean(a64 * a64) + 1e-12))
        pk_db = float(20.0 * np.log10(np.max(np.abs(a64)) + 1e-12))
        if rms_db < -65.0:
            return None
        return {
            "frames": int(len(audio)),
            "duration_s": round(len(audio) / SR, 2),
            "rms_dbfs": round(rms_db, 2),
            "peak_dbfs": round(pk_db, 2),
            "file_bytes": os.path.getsize(os.path.realpath(src_path)),
        }
    except Exception:
        return None
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def symlink_existing():
    """Symlink deduplicated existing raw files from real_corpus/raw."""
    seen_hashes = {}
    entries = []
    for fname in sorted(os.listdir(EXISTING_RAW)):
        src = os.path.join(EXISTING_RAW, fname)
        if not os.path.isfile(src):
            continue
        h = sha256_file(src)
        if h in seen_hashes:
            print(f"  [DEDUP] skipping duplicate {fname} == {seen_hashes[h]}")
            continue
        seen_hashes[h] = fname
        dst = os.path.join(RAW, fname)
        if not os.path.lexists(dst):
            os.symlink(src, dst)
        if fname.endswith(".flac") and fname[:2].isdigit():
            genre = sqam_genre(fname)
            origin = "sqam_existing"
        else:
            # Extract genre prefix like rock_indie_1_...
            parts = fname.split("_")
            genre = "_".join(parts[:2]) if len(parts) >= 3 else "archive_existing"
            if fname.startswith("electronic_dub_bass"):
                genre = "electronic_dub_bass"
            elif fname.startswith("classical_piano_orch"):
                genre = "classical_piano_orch"
            origin = "archive_existing"
        entries.append((genre, fname, dst, origin, h))
    return entries, seen_hashes


def gather_all_sqam():
    items = []
    try:
        repo = fetch_json("https://api.github.com/repos/pardeyke/amaf")
        branch = repo.get("default_branch", "main")
        tree = fetch_json(f"https://api.github.com/repos/pardeyke/amaf/git/trees/{branch}?recursive=1")
        flacs = sorted(
            t["path"] for t in tree.get("tree", []) if t["path"].lower().endswith((".flac", ".wav"))
        )
        print(f"Found {len(flacs)} audio files in pardeyke/amaf ({branch})", flush=True)
        for p in flacs:
            bn = os.path.basename(p)
            raw_url = f"https://raw.githubusercontent.com/pardeyke/amaf/{branch}/{urllib.parse.quote(p)}"
            items.append((sqam_genre(bn), bn, raw_url, "sqam_amaf"))
    except Exception as e:
        print(f"amaf lookup failed: {e}", flush=True)
    return items


def gather_more_archive(existing_names, target_total=40):
    queries = [
        ("heavy_metal", 'collection:netlabels AND (subject:metal OR subject:"heavy metal" OR subject:punk OR subject:hardcore) AND format:"VBR MP3"', 5),
        ("hiphop_rap", 'collection:netlabels AND (subject:"hip hop" OR subject:rap OR subject:boom-bap OR subject:instrumental) AND format:"VBR MP3"', 5),
        ("edm_trap_subbass", 'collection:netlabels AND (subject:trap OR subject:dubstep OR subject:edm OR subject:dnb OR subject:"drum and bass" OR subject:electro) AND format:"VBR MP3"', 5),
        ("solo_vocals", 'collection:netlabels AND (subject:vocal OR subject:singer OR subject:acapella OR subject:choir) AND format:"VBR MP3"', 4),
        ("podcast_speech", 'collection:podcasts AND format:"VBR MP3"', 4),
        ("speech_librivox", 'collection:librivoxaudio AND language:eng AND format:"64Kbps MP3"', 4),
        ("acoustic_jazz", 'collection:netlabels AND (subject:jazz OR subject:swing OR subject:blues) AND format:"VBR MP3"', 5),
        ("classical_orchestra", 'collection:netlabels AND (subject:orchestra OR subject:symphony OR subject:piano OR subject:violin OR subject:chamber) AND format:"VBR MP3"', 5),
        ("movie_sfx_foley", '(collection:sound_effects OR subject:"sound effects" OR subject:foley OR subject:"field recording") AND format:"VBR MP3"', 5),
        ("funk_percussion", 'collection:netlabels AND (subject:funk OR subject:soul OR subject:drums OR subject:percussion) AND format:"VBR MP3"', 4),
    ]
    picked = []
    seen_idents = set()
    for name in existing_names:
        seen_idents.add(name.lower())

    for genre, q, want in queries:
        url = (
            "https://archive.org/advancedsearch.php?q="
            + urllib.parse.quote(q)
            + "&fl[]=identifier&fl[]=title&rows=18&output=json"
        )
        try:
            docs = fetch_json(url, timeout=20)["response"]["docs"]
        except Exception as e:
            print(f"  archive search failed for {genre}: {e}", flush=True)
            continue
        got = 0
        for d in docs:
            if got >= want:
                break
            ident = d["identifier"]
            if ident.lower() in seen_idents or any(ident[:18].lower() in x for x in seen_idents):
                continue
            try:
                meta = fetch_json(f"https://archive.org/metadata/{ident}/files", timeout=15)
                files = meta.get("result", [])
            except Exception:
                continue
            cand = None
            for f in files:
                fname = f.get("name", "")
                sz = int(f.get("size", 0) or 0)
                low = fname.lower()
                # Keep files compact (300 KB - 8.5 MB) to maintain tight disk budget!
                if (low.endswith(".mp3") or low.endswith(".flac") or low.endswith(".ogg")) and 300_000 <= sz <= 8_500_000:
                    if low.endswith(".ogg"):
                        continue  # afconvert doesn't decode ogg natively on macOS
                    cand = (fname, sz)
                    break
            if cand:
                fname, sz = cand
                dl = f"https://archive.org/download/{ident}/{urllib.parse.quote(fname)}"
                safe_name = f"{genre}_{got+1}_{ident[:22]}_{os.path.basename(fname)}"
                safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in safe_name)
                if safe_name.lower() in seen_idents:
                    continue
                seen_idents.add(ident.lower())
                seen_idents.add(safe_name.lower())
                picked.append((genre, safe_name, dl, "archive_new"))
                got += 1
        print(f"  Archive genre {genre:20s}: found {got}/{want} candidates", flush=True)
    return picked


def main():
    t0 = time.time()
    print("=== Step 1: Symlinking existing real_corpus/raw tracks ===", flush=True)
    existing_entries, seen_hashes = symlink_existing()
    existing_names = {e[1] for e in existing_entries}
    print(f"Linked {len(existing_entries)} unique existing tracks.", flush=True)

    print("\n=== Step 2: Discovering remaining EBU SQAM tracks + diverse Internet Archive tracks ===", flush=True)
    sqam_all = gather_all_sqam()
    sqam_new = [x for x in sqam_all if x[1] not in existing_names]
    print(f"New EBU SQAM tracks to fetch: {len(sqam_new)}", flush=True)

    archive_new = gather_more_archive(existing_names)
    print(f"New Internet Archive tracks to fetch: {len(archive_new)}", flush=True)

    to_fetch = sqam_new + archive_new

    def _dl_one(item):
        genre, fname, url, origin = item
        dest = os.path.join(RAW, fname)
        ok = download_file(url, dest)
        if not ok:
            return None
        return (genre, fname, dest, origin, url)

    print(f"\n=== Step 3: Downloading {len(to_fetch)} new source tracks in parallel ===", flush=True)
    downloaded = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_dl_one, to_fetch):
            if res is not None:
                downloaded.append(res)
    print(f"Successfully downloaded {len(downloaded)}/{len(to_fetch)} tracks in {time.time()-t0:.1f}s.", flush=True)

    # Deduplicate all files by SHA256
    all_candidates = []
    for genre, fname, dst, origin, h in existing_entries:
        all_candidates.append((genre, fname, dst, origin, "", h))
    for genre, fname, dst, origin, url in downloaded:
        h = sha256_file(dst)
        if h in seen_hashes:
            print(f"  [DEDUP] removing duplicate download {fname}")
            os.remove(dst)
            continue
        seen_hashes[h] = fname
        all_candidates.append((genre, fname, dst, origin, url, h))

    print(f"\n=== Step 4: Probing & validating {len(all_candidates)} source tracks with afconvert ===", flush=True)
    def _probe_one(item):
        genre, fname, dst, origin, url, h = item
        info = probe_audio(dst)
        if info is None:
            if origin != "sqam_existing" and origin != "archive_existing" and os.path.exists(dst) and not os.path.islink(dst):
                os.remove(dst)
            return None
        return {
            "id": os.path.splitext(fname)[0],
            "filename": fname,
            "raw_path": dst,
            "genre": genre,
            "origin": origin,
            "source_url": url,
            "sha256": h,
            **info,
        }

    manifest = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_probe_one, all_candidates):
            if res is not None:
                manifest.append(res)

    manifest.sort(key=lambda x: (x["genre"], x["id"]))
    mpath = os.path.join(BASE, "sources_manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)

    tot_s = sum(m["duration_s"] for m in manifest)
    tot_mb = sum(m["file_bytes"] for m in manifest) / (1024 * 1024)
    by_genre = {}
    for m in manifest:
        by_genre[m["genre"]] = by_genre.get(m["genre"], 0) + 1
    print(f"\n=== DONE in {time.time()-t0:.1f}s ===", flush=True)
    print(f"Total validated real source recordings: {len(manifest)} ({tot_s/60.0:.1f} minutes total, {tot_mb:.1f} MB raw)", flush=True)
    for g, cnt in sorted(by_genre.items()):
        print(f"  {g:26s}: {cnt:3d} tracks")
    print(f"Manifest saved -> {mpath}", flush=True)


if __name__ == "__main__":
    main()
