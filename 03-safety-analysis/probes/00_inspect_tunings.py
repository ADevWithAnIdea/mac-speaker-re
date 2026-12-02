#!/usr/bin/env python3
"""Inspect raw AID37 and AID44 LSM + SysID tuning parameters from .austrip and flow plists."""
import json
import plistlib
import struct

OUT_PATH = "/Users/user/gravity/audio_investigation/safety_analysis/results/00_tuning_params.json"


def parse_aupreset(ap):
    data = ap.get("data", b"")
    if len(data) < 12:
        return {}
    scope, cnt = struct.unpack(">II", data[4:12])
    out = {}
    pos = 12
    for _ in range(cnt):
        pid, val = struct.unpack(">If", data[pos : pos + 8])
        out[pid] = float(val)
        pos += 8
    return out


def main():
    summary = {}
    for aid, nch in [("AID37", 4), ("AID44", 2)]:
        strip_path = f"/System/Library/Audio/Tunings/{aid}/DSP/Strips/builtin_speaker_out_general.austrip"
        intro_path = f"/Users/user/gravity/audio_investigation/universal_analysis/introspect/{aid}_general.json"
        strip = plistlib.load(open(strip_path, "rb"))
        intro = json.load(open(intro_path))

        lsm_intro = [b for b in intro["boxes"] if b["subtype"] == "lsm2"][0]
        id_to_name = {p["id"]: p["name"] for p in lsm_intro["params"]}
        lsm_eff = [e for e in strip["strips"][0]["effects"] if e.get("displayname") == "LSM"][0]
        raw_pm = parse_aupreset(lsm_eff["aupreset"])

        # Map groups
        # Model banks: hi = 3..17 (15 banks? Note: in introspect, 15=ch0,1? Wait let's check which hi differ from defaults!)
        grps = {}
        for pid, val in sorted(raw_pm.items()):
            grps.setdefault(pid >> 10, {})[pid] = val

        print(f"\n==================== {aid} (nch={nch}) RAW AUSTrip LSM ====================")
        print("Global hi=0:")
        for pid, val in grps.get(0, {}).items():
            print(f"  {pid:8d} {id_to_name.get(pid, '?'):45s} = {val}")
        print("Global hi=1024:")
        for pid, val in grps.get(1024, {}).items():
            print(f"  {pid:8d} {id_to_name.get(pid, '?'):45s} = {val}")

        # Thermal banks: hi = 18..21
        print("Thermal banks (hi=18..21):")
        for hi in range(18, 22):
            if hi not in grps:
                continue
            vals = {id_to_name.get(pid, str(pid)): v for pid, v in grps[hi].items()}
            print(f"  hi={hi} (base={hi<<10}): Rth_vc={vals.get('VoiceCoilThermalResistance')}, tau_vc={vals.get('VoiceCoilThermalPeriod')}, "
                  f"Rth_mag={vals.get('MagnetThermalResistance')}, tau_mag={vals.get('MagnetThermalPeriod')}, "
                  f"Tamb={vals.get('AmbientTemperature')}, Rcal={vals.get('VoiceCoilResistanceAtCalibrationTemperatureOhms')}@{vals.get('VoiceCoilCalibrationTemperatureCelcius')}C, "
                  f"alpha20={vals.get('AverageAlphaAt20C')}")

        # Electromechanical banks: hi = 15..17 (and 3..14)
        print("Electromechanical banks (hi=15..17):")
        for hi in [3, 4, 15, 16, 17]:
            if hi not in grps:
                continue
            vals = {id_to_name.get(pid, str(pid)): v for pid, v in grps[hi].items()}
            print(f"  hi={hi} (base={hi<<10}): Rdc={vals.get('RdcOhms')}, Bl={vals.get('BlTeslaMeterResonator1')}, "
                  f"Mms_g={vals.get('MmsGramsResonator1')}, Rms={vals.get('RmsKiloGramsPerSecondsResonator1')}, "
                  f"Kms={vals.get('KmsNewtonPerMeterResonator1')}, UseComp={vals.get('UseCompensation')}, "
                  f"f_des={vals.get('DesiredResonatorFrequency')}, Q_des={vals.get('DesiredResonatorQuality')}")

        # Per-channel limit banks: hi = 1034..1041 (8 channels max)
        print("Per-channel limit banks (hi=1034..1037):")
        for ch_idx, hi in enumerate(range(1034, 1034 + nch)):
            if hi not in grps:
                continue
            vals = {id_to_name.get(pid, str(pid)): v for pid, v in grps[hi].items()}
            print(f"  ch={ch_idx} (hi={hi}, base={hi<<10}): Vfs={vals.get('VoltsFullScale')}, Rpar={vals.get('ParasiticResistance')}, "
                  f"Xmax={vals.get('DisplacementLimit')}, Thard={vals.get('TemperatureHardLimit')}, Tsoft={vals.get('TemperatureSoftLimit')}, "
                  f"Thead={vals.get('TemperatureHeadroom')}, MaxTAtt={vals.get('MaxTemperatureAttenuation')}, "
                  f"Vlim=({vals.get('VelocityLimit0')},{vals.get('VelocityLimit1')},{vals.get('VelocityLimit2')}), "
                  f"MaxVAtt={vals.get('MaxVelocityAttenuation')}, AmpLim={vals.get('AmplitudeLimit')}, "
                  f"Bands=({vals.get('BandCenter0')},{vals.get('BandCenter1')},{vals.get('BandCenter2')},{vals.get('BandCenter3')},{vals.get('BandCenter4')}), "
                  f"SysNum={vals.get('SystemNumber')}, BW={vals.get('Bandwidth')}, PwrGrp={vals.get('PowerGroupNumber')}")

        # Pilot tone banks: hi = 1, 22, 23
        print("Pilot tone banks (hi=1, 22, 23):")
        for hi in [1, 22, 23]:
            if hi not in grps:
                continue
            vals = {id_to_name.get(pid, str(pid)): v for pid, v in grps[hi].items()}
            print(f"  hi={hi} (base={hi<<10}): {vals}")

        # Power rails & limits: hi = 1025
        print("Power bank (hi=1025):")
        vals = {id_to_name.get(pid, str(pid)): v for pid, v in grps.get(1025, {}).items()}
        print(" ", {k: v for k, v in vals.items() if "Power" in k or "Rail" in k or "CPMS" in k})

        # Also check flow plist
        flow_path = f"/System/Library/Audio/Tunings/{aid}/DSP/Strips/{aid.lower()}-aufx-flow-appl.plist"
        flow_d = plistlib.load(open(flow_path, "rb"))
        print(f"Flow plist ({flow_path}): top keys={list(flow_d.keys())}")
        if "data" in flow_d:
            print(f"  data len={len(flow_d['data'])}")

        summary[aid] = {
            "nch": nch,
            "global_0": {id_to_name.get(k, str(k)): v for k, v in grps.get(0, {}).items()},
            "global_1024": {id_to_name.get(k, str(k)): v for k, v in grps.get(1024, {}).items()},
            "power_1025": {id_to_name.get(k, str(k)): v for k, v in grps.get(1025, {}).items()},
            "thermal_banks": {
                str(hi): {id_to_name.get(k, str(k)): v for k, v in grps[hi].items()}
                for hi in range(18, 22) if hi in grps
            },
            "mech_banks": {
                str(hi): {id_to_name.get(k, str(k)): v for k, v in grps[hi].items()}
                for hi in [15, 16, 17] if hi in grps
            },
            "channel_limits": {
                str(ch_idx): {id_to_name.get(k, str(k)): v for k, v in grps[1034 + ch_idx].items()}
                for ch_idx in range(nch) if (1034 + ch_idx) in grps
            },
            "pilot_banks": {
                str(hi): {id_to_name.get(k, str(k)): v for k, v in grps[hi].items()}
                for hi in [1, 22, 23] if hi in grps
            },
        }

    with open(OUT_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
