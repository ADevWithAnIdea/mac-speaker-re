# Clean-Room Black-Box Evidence Log — Deep Safety Math & 1-Hour Adversarial Torture (`safety_deep`)

- **Generated (UTC):** `2026-12-01T19:56:17Z`
- **Workspace:** `/Users/user/gravity/audio_investigation/safety_deep`
- **Targets:** `AID37` (4ch M4/M5 MacBook Air 13", `lsm2` + `lsid`), `AID42` (4ch `lsm2` + `lsid`), `AID44` (2ch MacBook Neo, open-loop `lsm2`), `AID35` (6ch MacBook Pro 16" M4 Max `spp3`), plus all 41 `AID*` Mac tuning directories under `/System/Library/Audio/Tunings/`.
- **Clean-Room Methodology:** Strictly public CoreAudio/AudioToolbox AudioUnit APIs (`AudioUnitRender`, `AudioUnitGetProperty`/`SetProperty`, `AudioUnitGetParameter`/`SetParameter`, `AudioUnitAddPropertyListener`), Apple tuning plist files (`/System/Library/Audio/Tunings/AID*/`), and open-source `beatdropd` (read-only). Zero Apple binary inspection (`otool`, `nm`, `strings`, `objdump`, `lldb`) was performed.
- **Disk Hygiene:** All five 1-hour (3,600 s = 172,800,000 samples each) torture tests streamed in-memory in 512-sample blocks using a shared C deterministic generator (`torture_gen.h`) and shared C physical speaker evaluator (`physics_eval.h`), producing ~1.2 MB 1-second telemetry CSVs with zero multi-GB `.f32` audio files on disk.

## Exact Reproduction Commands
```bash
# 1. Build clean-room hosts & shared C FFI torture library
clang -O2 -fobjc-arc -framework AudioToolbox -framework CoreFoundation -framework Foundation /Users/user/gravity/audio_investigation/safety_deep/safety_host_deep.m -o /Users/user/gravity/audio_investigation/safety_deep/safety_host_deep
clang -O2 -fobjc-arc -framework AudioToolbox -framework CoreFoundation -framework Foundation /Users/user/gravity/audio_investigation/safety_deep/torture_macos.m -o /Users/user/gravity/audio_investigation/safety_deep/torture_macos
clang -O2 -c /Users/user/gravity/audio_investigation/safety_deep/torture_ffi.c -o /Users/user/gravity/audio_investigation/safety_deep/libtorture_ffi.o && ar rcs /Users/user/gravity/audio_investigation/safety_deep/libtorture_ffi.a /Users/user/gravity/audio_investigation/safety_deep/libtorture_ffi.o
(cd /Users/user/gravity/audio_investigation/safety_deep/beatdrop_torture && cargo build --release --offline)

# 2. Experiments A-D (Deep mathematical characterization & 41-Mac fleet audit)
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expA_rdc_temp_coupling.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expB_multiband_velocity.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expB2_exact_basis_and_masking.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expB3_fit_filterbank_and_masking.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expB4_stft_and_mask_exact.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expC_thermal_law_and_saturation.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expC2_fit_closed_form_thermal.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expC5_precise_thermal_fit.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expC6_exact_release_and_fit.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expD_fleet_and_6spkr.py
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expD2_fleet_details.py

# 3. Experiment E (Five 1-hour / 3,600 s extreme adversarial torture runs)
/Users/user/gravity/audio_investigation/safety_deep/torture_macos full_aid37 /Users/user/gravity/audio_investigation/safety_deep/results/torture_macos_full_aid37.csv 3600
/Users/user/gravity/audio_investigation/safety_deep/torture_macos lsm_aid37 /Users/user/gravity/audio_investigation/safety_deep/results/torture_macos_lsm_aid37.csv 3600
/Users/user/gravity/audio_investigation/safety_deep/torture_macos lsm_aid44 /Users/user/gravity/audio_investigation/safety_deep/results/torture_macos_lsm_aid44.csv 3600
/Users/user/gravity/audio_investigation/safety_deep/beatdrop_torture/target/release/beatdrop_torture full_aid37 /Users/user/gravity/audio_investigation/real_corpus/AID37.json /Users/user/gravity/audio_investigation/safety_deep/results/torture_beatdropd_full_aid37.csv 3600
/Users/user/gravity/audio_investigation/safety_deep/beatdrop_torture/target/release/beatdrop_torture safety_aid37 /Users/user/gravity/audio_investigation/real_corpus/AID37.json /Users/user/gravity/audio_investigation/safety_deep/results/torture_beatdropd_safety_aid37.csv 3600
/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3 /Users/user/gravity/audio_investigation/safety_deep/probes/expE_analyze_torture.py
```

## SHA-256 Checksums of Preserved Artifacts
| File | Bytes | SHA-256 |
|---|---:|---|
| `ONE_HOUR_TORTURE.md` | 15361 | `4df25e7f9ce5c5ea9b3def68e508747dc731c9bb52889405cdddada031ce4fe9` |
| `SAFETY_DEEP_MATH.md` | 36852 | `d0e17f2ee4a4d211a45e7e1894bfaa09c74074753bf78b92ac8caf637eb5fcec` |
| `make_manifest.py` | 6541 | `38d9ce9c3ce90ae41611b19305c0fffc87cb639fced73bcc154a448cae8945bf` |
| `physics_eval.h` | 7923 | `62e613aade68a6105ecdd416ffef6714c83824a3c089947dd7a1e2d95aa5be84` |
| `safety_host_deep` | 71440 | `8a7a6dbfceae06d9cedf812aef780dc5b7d5ec61eceb151061889b469a07a18e` |
| `safety_host_deep.m` | 30094 | `d0c7141a67813f7e0651645acd83d45db6ae2ce22b02bef97dc51d9042d5bfa6` |
| `torture_ffi.c` | 750 | `c020319f786525b622d2253b53e50eb01d7f7e2c1c5d0cb8c5d652527d699008` |
| `torture_gen.h` | 9787 | `1f6a84ec49cce52ed2956981f69d2abd1d369ee7657ad05ec89717be211ee6b4` |
| `torture_macos` | 69632 | `5265a793176a00465744a202466a27f31185e059c860ecbb22bcc536248ce065` |
| `torture_macos.m` | 15768 | `fc49fc6e916f0a2b61e233cf9e1a18e390ae72b5dfc12059de1acb4a20322868` |
| `beatdrop_torture/Cargo.lock` | 6840 | `0f6d25db8e3ff7f5cfdde007d87051c4ddae908f7cb799c70e9d84ea04c7626a` |
| `beatdrop_torture/Cargo.toml` | 212 | `76184a83acd95d57a9b0562d107f2f571ffd231cac48b255867ea6d4edb38853` |
| `beatdrop_torture/build.rs` | 171 | `e6bdec0a595153e9a1019ddf6aeb5d400323aef44eec4f84b3358d2a8ad876c8` |
| `beatdrop_torture/src/dsp.rs` | 61105 | `4ff4210bd6072bca7e0388b01967129c0d3006b6d0d04d02e9a2c284834fb934` |
| `beatdrop_torture/src/main.rs` | 7777 | `69d7d12427fde956796eac6c4ad061415383b5f85ee0443b9cdef8881baf4343` |
| `probes/expA_rdc_temp_coupling.py` | 18686 | `b4f55b1d4280e7d177a773c153e403861be6d421f7721124bef04dd60a12e7c8` |
| `probes/expB2_exact_basis_and_masking.py` | 12269 | `e29babe822c63d06a5f7b354d9e48a98ac90f6f15c152ad75ccf64053fa8babd` |
| `probes/expB3_fit_filterbank_and_masking.py` | 10039 | `12897a1b7fde6f5c1386a0a71a4938158b98429cd607231286b4832615feb551` |
| `probes/expB4_stft_and_mask_exact.py` | 6801 | `2d763a58138877543d430e5984ab6a5ab20da6ac486e6dfe921f3c6fe6855cd1` |
| `probes/expB_multiband_velocity.py` | 20157 | `5f182e9c9c643d2c92a723a73e81b4fd70198fe263bab96e2873364981dad158` |
| `probes/expC2_fit_closed_form_thermal.py` | 13143 | `7b23c3943474efa35838a2454e85761e9a2b67b3d77f62be5f7b3edc51350908` |
| `probes/expC3_exact_controller_fit.py` | 18737 | `2a12ada10bd13239d73c5c93c6973e2c5eaaddf56c97b769a82e7c873c7a5650` |
| `probes/expC4_exact_fit_0p2db.py` | 13768 | `a045970b21825d38d1061e54be261cae0e529b659945ea019ecd8392426f28d2` |
| `probes/expC5_precise_thermal_fit.py` | 10817 | `28797275a34b395b84a59c3727cf88b682a24e875afb25ac4551c4b16f8039f6` |
| `probes/expC6_exact_release_and_fit.py` | 6320 | `e8cdbf377268fbaa33505c2dddf527723184a5d500ebda8b4cc5eccc08cc13f8` |
| `probes/expC_thermal_law_and_saturation.py` | 20680 | `b46ebb5f2a2e8b633c5953c543b072cba44e4a0925129cae3f4f11074a1b5b0d` |
| `probes/expD2_fleet_details.py` | 11337 | `d1e2044ec2ad149e703a6a363fabec7cd3b52bceac52f05ab6f30ac181528aa4` |
| `probes/expD_fleet_and_6spkr.py` | 17377 | `a42da0cbeb7c664571b4b4061af2f370ae7007e1a340d0719110d1ac97d98ef4` |
| `probes/expE_analyze_torture.py` | 7533 | `2509e994568aaaebf2dc108ef309751944ea99d31df187c69bfc76a161784853` |
| `results/expA_rdc_temp_coupling.json` | 25117 | `d794ddbc6297ad39f5930ea12d950b3ed6d935cbc01142afddd334cd204f9655` |
| `results/expB2_basis_and_masking.json` | 12125 | `fcbd2c969706fc91a357f8f1fd80deaa0a5ffd7bba2647b1320e90a436150ddf` |
| `results/expB3_exact_math.json` | 6958 | `992f9f41a06601b0f54ddc14d543b84eee78dd02908185c8f9c7008a2c3b11e1` |
| `results/expB4_stft_and_mask_exact.json` | 3126 | `964bf4310f9fce90a1425682a53129b1dc3498b4ca36a1a624613a904f76fd25` |
| `results/expB_multiband_velocity.json` | 123194 | `d1fd106fc8504675c157eae1afd8dd4c0eb9a620990e6192cda674f280d7dd80` |
| `results/expC2_closed_form_fit.json` | 9621 | `7c84b646334ee5adc05590c0f29baa1b01179627b4ac7843a7b596e6e79936be` |
| `results/expC3_controller_fit.json` | 1302 | `35d6dbbf622a92353091d43f023cf390fdf9d9204f7d5353a46af9d214381873` |
| `results/expC4_exact_law.json` | 1812 | `05124225f7e7cddb39487811c3e7cd8c1df90eba7793d697d2a3cd0a06605a52` |
| `results/expC5_precise_fit.json` | 2004 | `eeb7b2dffdca6f567a2ed62aac47170df75b59715d113da930f4e2e3b9125361` |
| `results/expC6_exact_release_and_fit.json` | 1387 | `ac53308a439683a22afe9b1d5dec3cade93b0c53fab17314c60de54653e49450` |
| `results/expC_thermal_law.json` | 231401 | `d89c53dc96745d7bd4342adf30eee2f70721964351b392ed08880458acc7b245` |
| `results/expD2_fleet_details.json` | 54131 | `73281604337c8224a41223e2a543d4ae88819f0c98555cc1b168da57f14b4aae` |
| `results/expD3_fleet_table.json` | 16384 | `1e1982f46ae479380a8d853fc3499b4324999e924d0739e6500acfb9d12af9b4` |
| `results/expD_fleet_and_6spkr.json` | 44996 | `17b15a3017a6fedc5c1c60695cd4d1bb67a1dc3bc23677eb190681fd8ed0a9d8` |
| `results/expE_one_hour_summary.json` | 124056 | `8de5af6fd2635f141b418387c0583b4725ab730143b2f5df59b05487bebb511c` |
| `results/torture_beatdropd_full_aid37.csv` | 1248036 | `2ba4eab31d85895259a05f5c9c13dbd6337208d4a3a43785a21d821425d9b89c` |
| `results/torture_beatdropd_safety_aid37.csv` | 1258657 | `f1d855a0605f5af64ecdfac8c168988d4951517f32195464e284e5f4467d7e6b` |
| `results/torture_macos_full_aid37.csv` | 1242528 | `2acf944ed0fc61823c9576721c013754aff5f26e793c4b539c875740e8a46073` |
| `results/torture_macos_lsm_aid37.csv` | 1277456 | `51db48815c29f4396ede9e7e0e84ec7e771ba0bcef0c14bdda20b8d2d2ddc654` |
| `results/torture_macos_lsm_aid44.csv` | 661049 | `08ab0d658b9038858e8b71702bfccbac065f499c3f53d742a1df74785fdd1617` |
