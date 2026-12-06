"""Comprehensive verification suite for AUToneMeister dynamic EQ clean-room breakthroughs.

Tests:
  1. Isolated per-dynamic-slot breakdown (OLD stage08 vs NEW prototype) across
     Tone1 Slot 1 and Tone2 Slots 0, 2, 3, 8, 10, 13 on system_sounds_v075,
     system_sounds_v025, music_synth_v100, and step_transients_v100.
  2. Multi-block-size verification (bs = 1, 64, 256, 512) on isolated dynamic slots.
  3. Full unpadded 03_Tone1 and 05_Tone2 (OLD vs NEW) across all 8 verify_all tracks
     plus system_sounds_v025_Poff and system_sounds_v050_Poff (10 tracks total).
  4. Dynamic-only Tone2 cascade (oracle static output + 6 dynamic slots in order,
     separating Tone2's static Slot 14 residual owned by the Tone3 static subagent).
"""
from __future__ import annotations

import array
import ctypes
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REIMPL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REIMPL_DIR))

import oracle
from stages.stage03_tone1 import Stage03Tone1, load_tmst_2ch_params
from stages.stage05_tone2 import Stage05Tone2

PROBES_DIR = Path(__file__).resolve().parent
C_PATH = PROBES_DIR / "probe_tone_dyn_close.c"
DYLIB_PATH = PROBES_DIR / "libprobe_dyn.dylib"


def compile_proto() -> ctypes.CDLL:
    subprocess.run(
        [
            "clang",
            "-O2",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            "-o",
            str(DYLIB_PATH),
            str(C_PATH),
            "-lm",
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(DYLIB_PATH))
    lib.run_dyn15_proto.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
    ]
    lib.run_dyn15_proto.restype = None

    lib.run_dyn17_proto.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
    ]
    lib.run_dyn17_proto.restype = None
    return lib


def run_slot_proto(
    lib: ctypes.CDLL,
    in2: array.array,
    d: Dict,
    bs: int = 512,
    fs: float = 48000.0,
) -> array.array:
    n_frames = len(in2) // 2
    L = array.array("f", in2[0::2])
    R = array.array("f", in2[1::2])
    Lp = (ctypes.c_float * n_frames).from_buffer(L)
    Rp = (ctypes.c_float * n_frames).from_buffer(R)
    if d["tp"] == 15:
        lib.run_dyn15_proto(
            Lp, Rp, n_frames, bs, fs,
            d["f0"], d["q"], d["g_db"], d["ratio"], d["thresh"],
            d["ch_mask"], d["att_ms"], d["rel_ms"], d["ar_en"],
        )
    else:
        lib.run_dyn17_proto(
            Lp, Rp, n_frames, bs, fs,
            d["f0"], d["g_db"], d["ratio"], d["thresh"],
            d["ch_mask"], d["att_ms"], d["rel_ms"], d["ar_en"],
        )
    out = array.array("f", [0.0]) * (2 * n_frames)
    out[0::2] = L
    out[1::2] = R
    return out


def count_zero_ulp_blocks(ref: array.array, pred: array.array, bs: int = 512) -> Tuple[int, int]:
    n_frames = len(ref) // 2
    n_blks = (n_frames + bs - 1) // bs
    z = 0
    for b in range(n_blks):
        s = b * bs * 2
        e = min(n_frames, (b + 1) * bs) * 2
        if ref[s:e] == pred[s:e]:
            z += 1
    return z, n_blks


def get_dyn_slots(box_name: str, mvsc: float = 0.75) -> List[Dict]:
    params, slot_bases, aux_bases, ar_bases = load_tmst_2ch_params(box_name)
    aux_map = {}
    for bid in aux_bases:
        if int(round(params[bid + 1])) & 2:
            aux_map[int(round(params[bid + 0]))] = (
                params[bid + 2], params[bid + 3], params[bid + 4], params[bid + 5],
                int(round(params[bid + 6])), params[bid + 7], params[bid + 8], params[bid + 9],
            )
    dyn_list = []
    dyn_ord = 0
    for s, bid in enumerate(slot_bases):
        st = int(round(params[bid + 0]))
        tp = int(round(params[bid + 1]))
        if (st & 2) == 0 or tp not in (15, 17):
            continue
        g = params[bid + 2]
        f0 = params[bid + 3]
        if s in aux_map:
            a, b, gb, fb, me, m, gm, fm = aux_map[s]
            v = mvsc
            if v <= a:
                pass
            elif v >= b:
                g, f0 = gb, fb
            elif me:
                if v <= m:
                    t = (v - a) / (m - a) if m > a else 0.0
                    g = g + t * (gm - g)
                    f0 = f0 * ((fm / f0) ** t)
                else:
                    t = (v - m) / (b - m) if b > m else 0.0
                    g = gm + t * (gb - gm)
                    f0 = fm * ((fb / fm) ** t)
            else:
                t = (v - a) / (b - a) if b > a else 0.0
                g = g + t * (gb - g)
                f0 = f0 * ((fb / f0) ** t)
        ar_bid = ar_bases[dyn_ord]
        dyn_list.append(
            dict(
                slot=s,
                dyn_ord=dyn_ord,
                tp=tp,
                g_db=g,
                f0=f0,
                q=params[bid + 4],
                ratio=params[bid + 5],
                thresh=params[bid + 6],
                ch_mask=int(round(params[bid + 7])),
                att_ms=params[ar_bid + 0],
                rel_ms=params[ar_bid + 1],
                ar_en=int(round(params[ar_bid + 2])),
            )
        )
        dyn_ord += 1
    return dyn_list


def make_isolate_overrides(
    box_name: str, keep_slot: int, d: Dict
) -> Dict[int, float]:
    params, slot_bases, aux_bases, _ = load_tmst_2ch_params(box_name)
    ovr: Dict[int, float] = {}
    for s, bid in enumerate(slot_bases):
        if s != keep_slot:
            ovr[bid + 0] = 1.0
    for bid in aux_bases:
        ovr[bid + 1] = 1.0
    ovr[14 + keep_slot * 10 + 2] = d["g_db"]
    ovr[14 + keep_slot * 10 + 3] = d["f0"]
    ovr[616] = d["att_ms"]
    ovr[617] = d["rel_ms"]
    ovr[618] = float(d["ar_en"])
    return ovr


def run_full_stage_proto(
    lib: ctypes.CDLL,
    box_name: str,
    StageCls,
    in2: array.array,
    mvsc: float,
    bs: int = 512,
) -> array.array:
    params, slot_bases, aux_bases, _ = load_tmst_2ch_params(box_name)
    ovr_static = {
        14 + s * 10: 1.0
        for s, bid in enumerate(slot_bases)
        if int(round(params[bid + 1])) in (15, 17)
    }
    aux_map = {}
    for bid in aux_bases:
        if int(round(params[bid + 1])) & 2:
            aux_map[int(round(params[bid + 0]))] = (
                params[bid + 2], params[bid + 3], params[bid + 4], params[bid + 5],
                int(round(params[bid + 6])), params[bid + 7], params[bid + 8], params[bid + 9],
            )

    def run_bank(buf: array.array, mv: float) -> array.array:
        st_ovr = dict(ovr_static)
        for bid in aux_bases:
            st_ovr[bid + 1] = 1.0
        for s, bid in enumerate(slot_bases):
            if s in aux_map and int(round(params[bid + 1])) not in (15, 17):
                a, b, gb, fb, me, m, gm, fm = aux_map[s]
                g, f0 = params[bid + 2], params[bid + 3]
                if mv <= a:
                    pass
                elif mv >= b:
                    g, f0 = gb, fb
                elif me:
                    if mv <= m:
                        t = (mv - a) / (m - a) if m > a else 0.0
                        g = g + t * (gm - g)
                        f0 = f0 * ((fm / f0) ** t)
                    else:
                        t = (mv - m) / (b - m) if b > m else 0.0
                        g = gm + t * (gb - gm)
                        f0 = fm * ((fb / fm) ** t)
                else:
                    t = (mv - a) / (b - a) if b > a else 0.0
                    g = g + t * (gb - g)
                    f0 = f0 * ((fb / f0) ** t)
                st_ovr[bid + 2] = g
                st_ovr[bid + 3] = f0
        out = StageCls(mvsc=0.0, overrides=st_ovr).process_interleaved(buf, block_size=bs)
        for d in get_dyn_slots(box_name, mv):
            out = run_slot_proto(lib, out, d, bs=bs)
        return out

    out = run_bank(in2, mvsc)
    if aux_map and mvsc > 0.0:
        n_xf = min(len(in2) // 2, 1920)
        old_xf = run_bank(in2[: 2 * n_xf], 0.0)
        for n in range(n_xf):
            u = n / 1920.0
            w = u * u
            out[2 * n] = (1.0 - w) * old_xf[2 * n] + w * out[2 * n]
            out[2 * n + 1] = (1.0 - w) * old_xf[2 * n + 1] + w * out[2 * n + 1]
    return out


def main() -> None:
    lib = compile_proto()
    pad_frames = 8192
    pad = array.array("f", [0.0]) * (2 * pad_frames)

    print("=========================================================================")
    print("1. ISOLATED PER-DYNAMIC-SLOT BREAKDOWN (OLD stage08 vs NEW proto, bs=512)")
    print("=========================================================================")
    iso_tracks = [
        ("system_sounds_v075_Poff", 0.75),
        ("system_sounds_v025_Poff", 0.25),
        ("music_synth_v100_Poff", 1.00),
        ("step_transients_v100_Poff", 1.00),
    ]
    for bname, StageCls, in_file in [
        ("Tone1", Stage03Tone1, "02_VirtBass.f32"),
        ("Tone2", Stage05Tone2, "04_XTC.f32"),
    ]:
        for trk, mv in iso_tracks:
            if bname == "Tone1" and trk == "system_sounds_v025_Poff":
                continue
            in_buf = oracle.read_f32(oracle.CAPTURES_DIR / trk / in_file)
            in_pad = pad + in_buf
            print(f"\n--- {bname} | {trk} (mvsc={mv:.2f}, n={len(in_buf)//2}) ---")
            for d in get_dyn_slots(bname, mv):
                s = d["slot"]
                ovr = make_isolate_overrides(bname, s, d)
                ovr_l = [(bname, p, v) for p, v in ovr.items()]
                ref = oracle.run_box(bname, in_pad, in_ch=2, mvsc=0.0, block_size=512, overrides=ovr_l)[2 * pad_frames :]
                old_p = StageCls(mvsc=0.0, overrides=ovr).process_interleaved(in_pad, block_size=512)[2 * pad_frames :]
                new_p = run_slot_proto(lib, in_pad, d, bs=512)[2 * pad_frames :]
                co = oracle.compare_f32(ref, old_p)
                cn = oracle.compare_f32(ref, new_p)
                zo, nb = count_zero_ulp_blocks(ref, old_p, 512)
                zn, _ = count_zero_ulp_blocks(ref, new_p, 512)
                print(
                    f"  Slot {s:2d} (t{d['tp']} ar={d['ar_en']} f0={d['f0']:6.1f} g={d['g_db']:+5.1f}): "
                    f"OLD={co['snr_db']:6.2f} dB (max={co['max_abs']:.6f} z0={zo:4d}/{nb}) -> "
                    f"NEW={cn['snr_db']:7.2f} dB (max={cn['max_abs']:.6f} z0={zn:4d}/{nb})"
                )

    print("\n=========================================================================")
    print("2. BLOCK-SIZE INVARIANCE (bs = 1, 64, 256, 512 on step_transients 81920f)")
    print("=========================================================================")
    st_t1 = oracle.read_f32(oracle.CAPTURES_DIR / "step_transients_v100_Poff" / "02_VirtBass.f32")[: 2 * 81920]
    st_t2 = oracle.read_f32(oracle.CAPTURES_DIR / "step_transients_v100_Poff" / "04_XTC.f32")[: 2 * 81920]
    for bname, buf, d in [
        ("Tone1", st_t1, get_dyn_slots("Tone1", 1.0)[0]),
    ] + [("Tone2", st_t2, d) for d in get_dyn_slots("Tone2", 1.0)]:
        ovr = make_isolate_overrides(bname, d["slot"], d)
        ovr_l = [(bname, p, v) for p, v in ovr.items()]
        in_p = pad + buf
        parts = []
        for bs in [1, 64, 256, 512]:
            ref = oracle.run_box(bname, in_p, in_ch=2, mvsc=0.0, block_size=bs, overrides=ovr_l)[2 * pad_frames :]
            pred = run_slot_proto(lib, in_p, d, bs=bs)[2 * pad_frames :]
            c = oracle.compare_f32(ref, pred)
            parts.append(f"bs={bs:3d}: {c['snr_db']:6.2f} dB (d={c['diffs']})")
        print(f"  {bname} Slot {d['slot']:2d} (t{d['tp']} ar={d['ar_en']}): " + " | ".join(parts))

    print("\n=========================================================================")
    print("3. FULL UNPADDED 03_Tone1 & 05_Tone2 ACROSS ALL 10 TRACKS (OLD vs NEW)")
    print("=========================================================================")
    all_tracks = [
        ("system_sounds_v025_Poff", 0.25),
        ("system_sounds_v050_Poff", 0.50),
        ("system_sounds_v075_Poff", 0.75),
        ("system_sounds_v100_Poff", 1.00),
        ("system_sounds_v100_Pdef", 1.00),
        ("speech_v100_Poff", 1.00),
        ("speech_v100_Pdef", 1.00),
        ("music_synth_v100_Poff", 1.00),
        ("step_transients_v100_Poff", 1.00),
        ("stepped_pink_v100_Pdef", 1.00),
    ]
    print("\n[03_Tone1]")
    for trk, mv in all_tracks:
        cap = oracle.CAPTURES_DIR / trk
        if not (cap / "03_Tone1.f32").exists():
            continue
        in2 = oracle.read_f32(cap / "02_VirtBass.f32")
        ref = oracle.read_f32(cap / "03_Tone1.f32")
        old_p = Stage03Tone1(mvsc=mv).process_interleaved(in2, block_size=512)
        new_p = run_full_stage_proto(lib, "Tone1", Stage03Tone1, in2, mv, bs=512)
        co = oracle.compare_f32(ref, old_p)
        cn = oracle.compare_f32(ref, new_p)
        zn, nb = count_zero_ulp_blocks(ref, new_p, 512)
        print(
            f"  {trk:26s}: OLD={co['snr_db']:6.2f} dB (max={co['max_abs']:.6f}) -> "
            f"NEW={cn['snr_db']:6.2f} dB (max={cn['max_abs']:.6f}) | {cn['snr_db']-co['snr_db']:+6.2f} dB | z0={zn:4d}/{nb}"
        )

    print("\n[05_Tone2 — Total (Static + Dynamic)]")
    for trk, mv in all_tracks:
        cap = oracle.CAPTURES_DIR / trk
        if not (cap / "05_Tone2.f32").exists():
            continue
        in2 = oracle.read_f32(cap / "04_XTC.f32")
        ref = oracle.read_f32(cap / "05_Tone2.f32")
        old_p = Stage05Tone2(mvsc=mv).process_interleaved(in2, block_size=512)
        new_p = run_full_stage_proto(lib, "Tone2", Stage05Tone2, in2, mv, bs=512)
        co = oracle.compare_f32(ref, old_p)
        cn = oracle.compare_f32(ref, new_p)
        print(
            f"  {trk:26s}: OLD={co['snr_db']:6.2f} dB (max={co['max_abs']:.6f}) -> "
            f"NEW={cn['snr_db']:6.2f} dB (max={cn['max_abs']:.6f}) | {cn['snr_db']-co['snr_db']:+6.2f} dB"
        )

    print("\n[05_Tone2 — Dynamic-Only Cascade (all 6 dynamic slots, static bypassed, 8192-pad)]")
    params_t2, slot_bases_t2, aux_bases_t2, _ = load_tmst_2ch_params("Tone2")
    ovr_nost = {14 + s * 10: 1.0 for s in range(len(slot_bases_t2)) if s not in (0, 2, 3, 8, 10, 13)}
    for trk, mv in [
        ("system_sounds_v025_Poff", 0.25),
        ("system_sounds_v075_Poff", 0.75),
        ("speech_v100_Poff", 1.00),
        ("music_synth_v100_Poff", 1.00),
        ("step_transients_v100_Poff", 1.00),
        ("stepped_pink_v100_Pdef", 1.00),
    ]:
        cap = oracle.CAPTURES_DIR / trk
        in_pad = pad + oracle.read_f32(cap / "04_XTC.f32")
        dyn_slots = get_dyn_slots("Tone2", mv)
        d8 = dyn_slots[3]
        ovr_d = dict(ovr_nost)
        for bid in aux_bases_t2:
            ovr_d[bid + 1] = 1.0
        ovr_d[14 + 8 * 10 + 2] = d8["g_db"]
        ovr_d[14 + 8 * 10 + 3] = d8["f0"]
        ref_d = oracle.run_box("Tone2", in_pad, in_ch=2, mvsc=0.0, block_size=512, overrides=[("Tone2", p, v) for p, v in ovr_d.items()])[2 * pad_frames :]
        old_d = Stage05Tone2(mvsc=0.0, overrides=ovr_d).process_interleaved(in_pad, block_size=512)[2 * pad_frames :]
        out_d = array.array("f", in_pad)
        for d in dyn_slots:
            out_d = run_slot_proto(lib, out_d, d, bs=512)
        new_d = out_d[2 * pad_frames :]
        co = oracle.compare_f32(ref_d, old_d)
        cn = oracle.compare_f32(ref_d, new_d)
        print(
            f"  {trk:26s}: OLD={co['snr_db']:6.2f} dB (max={co['max_abs']:.6f}) -> "
            f"NEW={cn['snr_db']:6.2f} dB (max={cn['max_abs']:.6f}) | {cn['snr_db']-co['snr_db']:+6.2f} dB"
        )


if __name__ == "__main__":
    main()
