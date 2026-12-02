#!/usr/bin/env python3
"""
Clean-room .dspg + .austrip + .propstrip graph compiler for ALL 41 AID* Mac
speaker tunings. Produces a normalized JSON execution plan consumed by both
universal_host (Apple AU black-box runner) and universal_engine (clean-room DSP).
"""
import json
import os
import plistlib
import re
import struct
import sys

TUNINGS_ROOT = "/System/Library/Audio/Tunings"


def fourcc(n):
    if isinstance(n, str):
        return n
    return struct.pack(">I", int(n)).decode("ascii", errors="replace")


def parse_aupreset_dbgn(preset):
    """Read param 0 (gain dB) from standard CoreAudio AUPreset big-endian data blob."""
    data = preset.get("data", b"")
    if len(data) < 20:
        return 0.0
    # Layout: uint32(0), uint32(0), uint32(count), then count * (uint32 id, float32 val)
    cnt = struct.unpack(">I", data[8:12])[0]
    for i in range(cnt):
        off = 12 + i * 8
        if off + 8 > len(data):
            break
        pid, val = struct.unpack(">If", data[off:off+8])
        if pid == 0:
            return float(val)
    return 0.0


def strip_comments_and_preprocess(text):
    """Remove ; comments, parse [def k v], and evaluate [if [== [K] V] { ... }{ ... }]."""
    # Strip ; comments
    lines = []
    for line in text.splitlines():
        if ";" in line:
            line = line[:line.index(";")]
        lines.append(line)
    s = "\n".join(lines)

    # Collect macros (supports nested brackets like [def numRefChans [numChansOut]])
    macros = {"fs": "48000", "DEVICE_BRING_UP": "0"}
    out_lines = []
    for line in s.splitlines():
        m = re.match(r"^\s*\[def\s+(\w+)\s+(.+)\]\s*$", line)
        if m:
            macros[m.group(1)] = m.group(2).strip()
        else:
            out_lines.append(line)
    s = "\n".join(out_lines)
    # Resolve nested macros in macros dict
    for _ in range(4):
        for k in list(macros.keys()):
            for mk, mv in macros.items():
                macros[k] = macros[k].replace(f"[{mk}]", mv)

    # Evaluate [if [== [VAR] VAL] { then_block }{ else_block }] (also handles no else block)
    while True:
        m = re.search(r"\[if\s+\[==\s+\[(\w+)\]\s+(\w+)\]\s*\{", s)
        if not m:
            break
        var, val = m.group(1), m.group(2)
        cond = (macros.get(var, "0") == val)
        # Find matching } for then_block
        pos = m.end()
        depth = 1
        while pos < len(s) and depth > 0:
            if s[pos] == "{": depth += 1
            elif s[pos] == "}": depth -= 1
            pos += 1
        then_body = s[m.end():pos-1]
        # Skip whitespace to see if { else_block } follows
        rest = pos
        while rest < len(s) and s[rest] in " \t\r\n":
            rest += 1
        else_body = ""
        if rest < len(s) and s[rest] == "{":
            e_start = rest + 1
            pos = e_start
            depth = 1
            while pos < len(s) and depth > 0:
                if s[pos] == "{": depth += 1
                elif s[pos] == "}": depth -= 1
                pos += 1
            else_body = s[e_start:pos-1]
        # Find closing ]
        while pos < len(s) and s[pos] != "]":
            pos += 1
        end_if = pos + 1
        chosen = then_body if cond else else_body
        s = s[:m.start()] + chosen + s[end_if:]

    # Expand [macro] references
    for _ in range(3):
        for k, v in macros.items():
            s = s.replace(f"[{k}]", v)
    return s, macros


def compile_aid(aid, strip_variant="builtin_speaker_out_general.austrip"):
    dsp_dir = os.path.join(TUNINGS_ROOT, aid, "DSP")
    graph_path = os.path.join(dsp_dir, "Graphs", "builtin_speaker_out.dspg")
    strip_path = os.path.join(dsp_dir, "Strips", strip_variant)
    prop_path = os.path.join(dsp_dir, "Strips", "builtin_speaker_out_general.propstrip")
    if not os.path.exists(prop_path):
        prop_path = None

    with open(graph_path, "r", errors="replace") as f:
        raw = f.read()
    text, macros = strip_comments_and_preprocess(raw)

    with open(strip_path, "rb") as f:
        strip_pl = plistlib.load(f)
    eff_by_name = {e["displayname"]: e for e in strip_pl["strips"][0]["effects"]}

    props_by_box = {}
    if prop_path:
        with open(prop_path, "rb") as f:
            ppl = plistlib.load(f)
        for b in ppl.get("Boxes", []):
            props_by_box[b["Name"]] = b.get("Properties", [])

    # Parse formats (name -> channel count)
    formats = {}
    for m in re.finditer(r"^\s*format\s+(\S+)\s+\(\s*48000\s+(\d+)i?", text, re.M):
        formats[m.group(1)] = int(m.group(2))

    # Parse boxes
    boxes = {}
    for m in re.finditer(r"^\s*box\s+(\S+)\s+(?:\(([^)]+)\)|(\S+))\s+(\d+)\s+(\d+)", text, re.M):
        name = m.group(1)
        spec = (m.group(2) or m.group(3)).strip()
        parts = spec.split()
        if len(parts) == 2:
            kind = "au"
            au_type, au_sub = parts[0], parts[1]
        else:
            kind = parts[0]  # nfnp, split, join, sum, dbgn, reblocker, srlconverter, dead
            au_type, au_sub = "", ""
        boxes[name] = {
            "name": name, "kind": kind, "au_type": au_type, "au_sub": au_sub,
            "n_in_ports": int(m.group(4)), "n_out_ports": int(m.group(5)),
        }

    # Parse wires: wire SRC DST FMT
    # SRC/DST is either `name` or `(name port)`
    # FMT is either `(48000 N ...)` or `formatName`
    def parse_ep(tok):
        tok = tok.strip()
        if tok.startswith("("):
            p = tok[1:-1].split()
            return p[0], int(p[1])
        return tok, 0

    wires = []
    wire_re = re.compile(
        r"^\s*wire\s+(\([^)]+\)|\S+)\s+(\([^)]+\)|\S+)\s+(\([^)]+\)|\S+)",
        re.M
    )
    for m in wire_re.finditer(text):
        src, sp = parse_ep(m.group(1))
        dst, dp = parse_ep(m.group(2))
        fmt_tok = m.group(3).strip()
        if fmt_tok.startswith("("):
            fp = fmt_tok[1:-1].split()
            ch = int(re.match(r"(\d+)", fp[1]).group(1))
        else:
            ch = formats.get(fmt_tok, int(macros.get("numChansOut", "2")))
        wires.append({"src": src, "src_port": sp, "dst": dst, "dst_port": dp, "ch": ch})

    # Parse bindings
    graph_params = {}
    for m in re.finditer(r"^\s*param\s+(\S+)\s+([-0-9.]+)", text, re.M):
        graph_params[m.group(1)] = float(m.group(2))

    wire_graph_params = []
    for m in re.finditer(r"^\s*wireGraphParam\s+(\S+)\s+\(([^)]+)\)", text, re.M):
        gp = m.group(1)
        toks = m.group(2).split()
        bname = toks[0]
        pid = int(toks[1]) if toks[1].isdigit() else -1
        if pid >= 0:
            wire_graph_params.append({"graph_param": gp, "box": bname, "param_id": pid})

    wire_params = []
    for m in re.finditer(r"^\s*wireParam\s+\(([^)]+)\)\s+\(([^)]+)\)", text, re.M):
        st = m.group(1).split()
        dt = m.group(2).split()
        wire_params.append({
            "src_box": st[0], "src_param": int(st[1]),
            "dst_box": dt[0], "dst_param": int(dt[1]),
        })

    # Reachability from `in` (main audio path only; excludes `telemetry` and `ref`)
    adj = {}
    in_wires = {}
    for w in wires:
        adj.setdefault(w["src"], []).append(w)
        in_wires.setdefault(w["dst"], []).append(w)

    # BFS from `in`
    reachable = set()
    q = ["in"]
    while q:
        u = q.pop(0)
        if u in reachable:
            continue
        reachable.add(u)
        for w in adj.get(u, []):
            if w["dst"] != "ref":
                q.append(w["dst"])

    # Topological sort on reachable audio nodes (excluding `in`, `out`, `ref`)
    audio_nodes = [n for n in reachable if n not in ("in", "out", "ref")]
    indeg = {n: 0 for n in audio_nodes}
    for n in audio_nodes:
        for w in in_wires.get(n, []):
            if w["src"] in indeg:
                indeg[n] += 1
    order = []
    ready = [n for n in audio_nodes if indeg[n] == 0]
    while ready:
        # Preserve deterministic order
        ready.sort()
        u = ready.pop(0)
        order.append(u)
        for w in adj.get(u, []):
            v = w["dst"]
            if v in indeg:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)

    assert len(order) == len(audio_nodes), f"Cycle or unreached nodes in {aid}: {set(audio_nodes) - set(order)}"

    # Build clean execution steps with explicit wire IDs
    # Assign each unique (src, src_port) among reachable audio edges a buffer ID
    buf_map = {}
    buf_ch = {}
    def get_buf(src, sp, ch):
        key = (src, sp)
        if key not in buf_map:
            bid = len(buf_map)
            buf_map[key] = bid
            buf_ch[bid] = ch
        return buf_map[key]

    num_in = int(macros.get("numChansIn", "2"))
    num_out = int(macros.get("numChansOut", "2"))
    in_buf = get_buf("in", 0, num_in)

    steps = []
    for n in order:
        b = boxes[n]
        # Incoming audio wires (only from reachable sources; e.g., spp3 bus 1 is telemetry -> ignored!)
        iw = sorted([w for w in in_wires.get(n, []) if w["src"] in reachable], key=lambda w: w["dst_port"])
        ow = sorted([w for w in adj.get(n, []) if w["dst"] != "ref"], key=lambda w: w["src_port"])
        in_bufs = [get_buf(w["src"], w["src_port"], w["ch"]) for w in iw]
        # Unique output ports
        out_ports = {}
        for w in ow:
            out_ports[w["src_port"]] = w["ch"]
        out_bufs = [get_buf(n, p, out_ports[p]) for p in sorted(out_ports.keys())]

        step = {
            "name": n,
            "kind": b["kind"],
            "in_bufs": in_bufs,
            "out_bufs": out_bufs,
            "in_ch": sum(buf_ch[bi] for bi in in_bufs) if b["kind"] in ("join", "sum") else (buf_ch[in_bufs[0]] if in_bufs else 0),
            "out_ch": sum(buf_ch[bo] for bo in out_bufs) if b["kind"] == "split" else (buf_ch[out_bufs[0]] if out_bufs else 0),
        }
        if b["kind"] == "au":
            eff = eff_by_name.get(n)
            step["au_type"] = b["au_type"]
            step["au_sub"] = b["au_sub"]
            step["au_mfr"] = fourcc(eff["unit"]["manufacturer"]) if eff else "appl"
            step["in_buses"] = b["n_in_ports"]
            step["bypass"] = int(eff.get("bypass", 0)) if eff else 0
            step["props"] = props_by_box.get(n, [])
            # If spp3 has bus 1 telemetry, note telemetry channel count
            if b["n_in_ports"] > 1:
                tw = [w for w in in_wires.get(n, []) if w["dst_port"] == 1]
                step["telemetry_ch"] = tw[0]["ch"] if tw else 0
        elif b["kind"] == "dbgn":
            eff = eff_by_name.get(n)
            step["static_gain_db"] = parse_aupreset_dbgn(eff["aupreset"]) if eff else 0.0
        steps.append(step)

    # Final output buffer feeding `out`
    out_w = [w for w in in_wires.get("out", [])][0]
    out_buf = get_buf(out_w["src"], out_w["src_port"], out_w["ch"])

    plan = {
        "aid": aid,
        "graph_path": graph_path,
        "strip_path": strip_path,
        "prop_path": prop_path,
        "num_in": num_in,
        "num_out": num_out,
        "n_bufs": len(buf_map),
        "buf_ch": [buf_ch[i] for i in range(len(buf_map))],
        "in_buf": in_buf,
        "out_buf": out_buf,
        "steps": steps,
        "wire_graph_params": wire_graph_params,
        "wire_params": wire_params,
        "default_graph_params": graph_params,
    }
    return plan


def main():
    if len(sys.argv) >= 2:
        aid = sys.argv[1]
        sv = sys.argv[2] if len(sys.argv) >= 3 else "builtin_speaker_out_general.austrip"
        out_p = sys.argv[3] if len(sys.argv) >= 4 else None
        plan = compile_aid(aid, sv)
        if out_p:
            with open(out_p, "w") as f:
                json.dump(plan, f, indent=2)
        else:
            print(json.dumps(plan, indent=2))
    else:
        # Test compiling ALL 41 AIDs!
        aids = sorted([d for d in os.listdir(TUNINGS_ROOT) if d.startswith("AID")], key=lambda x: int(x[3:]))
        ok = 0
        for aid in aids:
            plan = compile_aid(aid)
            au_names = [s["name"] + ":" + s["au_sub"] + f"({s['in_ch']}->{s['out_ch']})" for s in plan["steps"] if s["kind"] == "au"]
            print(f"  {aid:5s} {plan['num_in']}->{plan['num_out']}ch  {len(plan['steps']):2d} steps | {', '.join(au_names)}")
            ok += 1
        print(f"\nCompiled {ok}/{len(aids)} AIDs cleanly!")


if __name__ == "__main__":
    main()
