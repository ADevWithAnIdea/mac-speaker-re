"""Black-box macOS AudioUnit oracle wrapper and bit-exact (0-ULP) comparator.

Strict clean-room interface: only invokes `universal_host` (public CoreAudio
AudioUnitRender / Parameter APIs) and compares raw IEEE-754 float32 bitstreams.
"""

from __future__ import annotations

import array
import json
import math
import os
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

INVESTIGATION_ROOT = Path("/Users/user/gravity/audio_investigation")
UNIVERSAL_HOST = INVESTIGATION_ROOT / "universal_analysis" / "universal_host"
PLANS_DIR = INVESTIGATION_ROOT / "universal_analysis" / "plans"
INTROSPECT_DIR = INVESTIGATION_ROOT / "universal_analysis" / "introspect"
CAPTURES_DIR = INVESTIGATION_ROOT / "stage_analysis" / "captures"
BITEXACT_ROOT = INVESTIGATION_ROOT / "bitexact_reimpl"
CACHE_DIR = BITEXACT_ROOT / "cache"


def load_introspect(plan_key: str = "AID37_general") -> dict:
    with open(INTROSPECT_DIR / f"{plan_key}.json", "r") as f:
        return json.load(f)


def get_box_params(plan_key: str, box_name: str) -> Dict[int, dict]:
    intro = load_introspect(plan_key)
    for b in intro["boxes"]:
        if b["name"] == box_name:
            return {p["id"]: p for p in b["params"]}
    raise KeyError(f"Box {box_name!r} not found in {plan_key}")


def get_box_params_by_name(plan_key: str, box_name: str) -> Dict[str, float]:
    intro = load_introspect(plan_key)
    for b in intro["boxes"]:
        if b["name"] == box_name:
            return {p["name"]: float(p.get("val", p.get("cur"))) for p in b["params"]}
    raise KeyError(f"Box {box_name!r} not found in {plan_key}")


def read_f32(path: Path | str) -> array.array:
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


def write_f32(path: Path | str, samples: Sequence[float]) -> None:
    a = samples if isinstance(samples, array.array) and samples.typecode == "f" else array.array("f", samples)
    with open(path, "wb") as f:
        f.write(a.tobytes())


def deinterleave(buf: array.array, n_ch: int) -> List[array.array]:
    n_frames = len(buf) // n_ch
    out = [array.array("f", [0.0]) * n_frames for _ in range(n_ch)]
    for c in range(n_ch):
        out[c] = array.array("f", buf[c::n_ch])
    return out


def interleave(channels: Sequence[array.array]) -> array.array:
    n_ch = len(channels)
    n_frames = len(channels[0])
    out = array.array("f", [0.0]) * (n_frames * n_ch)
    for c in range(n_ch):
        out[c::n_ch] = channels[c]
    return out


def run_box(
    box: str,
    in_samples: array.array,
    in_ch: int = 2,
    plan_key: str = "AID37_general",
    mvsc: float = 1.0,
    block_size: int = 512,
    protection: str = "off",
    pilot: str = "off",
    overrides: Optional[Sequence[Tuple[str, int, float]]] = None,
) -> array.array:
    """Render `in_samples` through an isolated macOS AU box via universal_host."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE_DIR) as td:
        in_path = Path(td) / "in.f32"
        out_path = Path(td) / "out.f32"
        write_f32(in_path, in_samples)
        cmd = [
            str(UNIVERSAL_HOST),
            "-j", str(PLANS_DIR / f"{plan_key}.json"),
            "-v", repr(float(mvsc)),
            "-b", str(block_size),
            "-P", protection,
            "-q", pilot,
            "-c", str(in_ch),
            "-O", box,
        ]
        if overrides:
            for obox, pid, val in overrides:
                cmd += ["-p", f"{obox}:{pid}={val!r}"]
        cmd += [str(in_path), str(out_path)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"universal_host failed:\nCMD: {' '.join(cmd)}\nSTDERR:\n{r.stderr}")
        return read_f32(out_path)


def compare_f32(ref: array.array, pred: array.array) -> dict:
    """Exact bit-level IEEE-754 float32 comparison."""
    assert len(ref) == len(pred), f"length mismatch: {len(ref)} vs {len(pred)}"
    br = ref.tobytes()
    bp = pred.tobytes()
    if br == bp:
        return {
            "exact": True,
            "n": len(ref),
            "diffs": 0,
            "max_ulp": 0,
            "max_abs": 0.0,
            "snr_db": math.inf,
            "first_diff": None,
        }
    ur = array.array("I"); ur.frombytes(br)
    up = array.array("I"); up.frombytes(bp)
    diffs = 0
    max_ulp = 0
    max_abs = 0.0
    sum_s = 0.0
    sum_d = 0.0
    first_diff = None
    for i, (xr, xp, ir, ip) in enumerate(zip(ref, pred, ur, up)):
        sum_s += xr * xr
        if ir != ip:
            diffs += 1
            d = abs(xr - xp)
            if d > max_abs:
                max_abs = d
            sum_d += d * d
            if (ir >> 31) == (ip >> 31):
                u = abs(ir - ip)
                if u > max_ulp:
                    max_ulp = u
            if first_diff is None:
                first_diff = (i, xr, xp, hex(ir), hex(ip))
    snr_db = 10.0 * math.log10((sum_s + 1e-30) / (sum_d + 1e-30))
    return {
        "exact": False,
        "n": len(ref),
        "diffs": diffs,
        "max_ulp": max_ulp,
        "max_abs": max_abs,
        "snr_db": snr_db,
        "first_diff": first_diff,
    }


def fmt_cmp(label: str, res: dict) -> str:
    if res["exact"]:
        return f"{label}: BYTE-EXACT (0/{res['n']} diffs, 0 ULP)"
    return (
        f"{label}: DIFF {res['diffs']}/{res['n']} "
        f"({100.0 * res['diffs'] / res['n']:.3f}%), "
        f"max_ulp={res['max_ulp']}, max_abs={res['max_abs']:.3e}, "
        f"SNR={res['snr_db']:.2f} dB, first={res['first_diff']}"
    )
