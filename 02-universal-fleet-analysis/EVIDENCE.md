# Universal Fleet Clean-Room Evidence & Provenance Record

- **Generated (UTC):** `2026-12-01T11:16:09.542647+00:00`
- **Host Environment:** `macOS 27.2.1 (26B131)` (`arm64`)
- **Fleet Coverage:** All 41 `AID*` directories in `/System/Library/Audio/Tunings/` (27 unique speaker strips, 15 unique `.dspg` topologies, 14 unique AU subtypes).
- **Preserved Artifacts:** 27 compiled graph JSON plans (`plans/`), 27 full public AU parameter introspection JSONs (`introspect/`), 135 reference capture files (`captures/`), 248 targeted black-box probe files (`probes/`), and 6 raw measurement JSON tables (`results/`).

## Clean-Room Attestation

100% clean-room discovery across all 41 AID* speaker tuning directories in /System/Library/Audio/Tunings/. Derived strictly from tuning data files (.dspg, .austrip, .propstrip, .plist), public AudioUnit C API parameter metadata (kAudioUnitProperty_ParameterList / ParameterInfo), and black-box AudioUnitRender input/output audio measurements. Zero Apple binary inspection, disassembly, decompilation, or symbol/string dumping.

## Exact Reproduction Commands

```sh
cd /Users/user/gravity/audio_investigation/universal_analysis
PY=/Users/user/gravity/bootloader-exclaves-neo/.venv/bin/python3

# 1. Survey all 41 AID* tuning directories (pure tuning data read)
$PY survey_fleet.py

# 2. Verify .dspg compiler across all 41 AID* graphs
$PY dspg_compiler.py

# 3. Compile generalized offline AU host and introspect all 27 unique Mac strips
clang -O2 -Wall -Wextra -fobjc-arc -framework AudioToolbox -framework Foundation -framework CoreFoundation universal_host.m -o universal_host
$PY introspect_fleet.py

# 4. Run targeted black-box primitive identification probes (all 13 tmst types, XTC W->FIR, VarEQ, LSM TS biquad, cfrk OS/flavors, vben LR crossover)
$PY probes/01_decode_all_fleet_primitives.py
$PY probes/02_derive_exact_closed_forms.py
$PY probes/03_verify_xtc_vareq_tone_vb_lsm.py
$PY probes/04_nail_xtc_vareq_vbdry_spp3.py

# 5. Run full-fleet end-to-end benchmark across all 27 unique strips (41/41 AIDs) + 5-architecture stage-isolated breakdown
$PY benchmark_fleet.py
$PY analysis_fleet_breakdown.py
```

## SHA-256 Checksums (Code, Host, Raw Results, and Key Captures)

| File | Bytes | SHA-256 |
|---|---:|---|
| `survey_fleet.py` | 9740 | `902041df98eabd520358249c80bdf9066688f0c4d915c1d018ecf1e094210332` |
| `dspg_compiler.py` | 12412 | `b1b8c4f30e17e9ca3c285f362b26b0d5b53aa0c18fd7b5136ed3ba7c9a50c540` |
| `universal_host.m` | 34424 | `db814b194dc496103b4495e4fa9b5286588b5b8f8c004affb20fb8ff013d809d` |
| `universal_host` | 71952 | `8369152fb8f14f1619afbebfc934aa9edd180df89e9e5fd566e418288850728b` |
| `introspect_fleet.py` | 7595 | `8f7a23e4d6a9f42ed713e9cc01a1db79ee5911f205ca1774f927e583e8cefc15` |
| `universal_engine.py` | 48087 | `ecfb2ecd66aabd72bcd74138e1ff34e8f7e5c4ee97ad49ff530ab0c6c927fbef` |
| `benchmark_fleet.py` | 7312 | `8fcadb724a770c9059443da60b0601d84bb4ed39e6d8ccfacf5a2ad451b8e5c2` |
| `analysis_fleet_breakdown.py` | 5939 | `c2abc2e126d35692ff93c28db68ca86cef9b1cbb7ab6f62e66367246d4faa67f` |
| `make_universal_manifest.py` | 7330 | `3ccf42b858e949000265dc7b5922773d2fb0551ac7ec4df438266bc5a9709eb0` |
| `probes/01_decode_all_fleet_primitives.py` | 12452 | `45273a2820eb99284453e6003e19fa743bb243ca552f4c59a12d041d195a58c9` |
| `probes/02_derive_exact_closed_forms.py` | 12185 | `7af162327ad989ae0271965482706a4550b58f401965c713eeb8fa3341ac5cfc` |
| `probes/03_verify_xtc_vareq_tone_vb_lsm.py` | 11811 | `65dec25a3245c1cadc3deaca74ea68d95f0ed84bf80874bd8f32c9d135f4432a` |
| `probes/04_nail_xtc_vareq_vbdry_spp3.py` | 11322 | `df6a2c3af7af08a6c35fff25a4dd7d8fc93e9dda7b633a12e43d1d47265bacd4` |
| `UNIVERSAL_ANALYSIS.md` | 18589 | `05e31c9e51421812469418d1ed077f2015e78c5db875b714d512be01b37c3839` |
| `results/fleet_survey.json` | 612150 | `b8297f979ccda927ce312be27f9b0923cbc20891d2b98f862dc5f6b3e725cfb5` |
| `results/fleet_enums.json` | 43664 | `56414a347f710c0d48761e7dfc889e46631ccf3da344e051fb261f3896593030` |
| `results/01_fleet_primitives.json` | 11629 | `f05613761e39c7a207dbc3488150223a3c04c5ba537496f1fb04b83724c73b30` |
| `results/02_closed_forms.json` | 175 | `3b18a5923d9d373cca61f64b32bc1f476248bb8ece713636b25267f0111d0a99` |
| `results/fleet_benchmark.json` | 27910 | `050ba7fe8177b36822f46444842c2a4b2f5104134c0aa091e58220da068936fc` |
| `results/stage_isolated_5archs.json` | 8654 | `a3ed317cfac2df5e8750247211ae89b18e8217e0b2835398c2cf5b6c4b6ed598` |
| `fleet_benchmark_commands.log` | 52719 | `60c09c1b05e7b2957ace2af40e0d81937f7ec46392d63ff500cdc9c73e45f9ad` |
| `captures/AID37_general/mu_v100_ref.f32` | 7680000 | `824dd8c9f21624dce911513816c2e68fdf85dd152db1a86ba8f922303ea0cdf6` |
| `captures/AID44_general/mu_v100_ref.f32` | 3840000 | `05e4634b0bef688c8f7665609c50bf4ce723e82a5719627d84020a1842ea536d` |
| `captures/AID44_general/sp_v050_ref.f32` | 3718128 | `6b420d9faf03ebf2799fa23c4cb0e4bfbbdd67e40271533cc802dd62588439c5` |
| `captures/AID28_general/mu_v100_ref.f32` | 11520000 | `bafe2fe653750d9ae2b791c124200c9e50d9d8e9d7c59adb5118524fa4429612` |
| `captures/AID21_general/mu_v100_ref.f32` | 11520000 | `5634a4b4f4e59e4610412bbfc258eeceb7ff1acf8f065f2390c5237725c171b5` |
| `captures/AID36_general/mu_v100_ref.f32` | 1920000 | `b2484a463c798611bf8cce52468f560cd016fbed1d5ee9d3c0d2e2c539668790` |
| `captures/AID13_general/sp_v050_ref.f32` | 7436256 | `bcc977b95ce512de23c4859796ac94652feba4d80f9e39eeb11586604a7a83e0` |
| `captures/AID22_general/sp_v050_ref.f32` | 7436256 | `4461eecad3faaa5066d99abc95a4d13ea44b36343200adf3be40b70a756cba7f` |
| `probes/tmst_type_07.f32` | 768000 | `5317d7c3aa1da5bdb21f7720e104866b1cb35910d40f58214cc05c3020b39885` |
| `probes/tmst_type_11.f32` | 768000 | `2b13b3dd14c5f2889b05916c08479e97b40c6244d280400046c01153df4269ca` |
| `probes/tmst_type_12.f32` | 768000 | `db7f4ffd6564e801ac2be5f392e4d1bd30bc3bc118c05c4645e634cd4ffa46cf` |
| `probes/tmst_type_14.f32` | 768000 | `485637baebbd359e9d899a170479ae28fcd1b00d768f9d7b1771fda56244ee3a` |
| `probes/tmst_type_17.f32` | 768000 | `87ac915e3edf78ec45399cae9eca195da40276673ddfcc6880833a5c1b483b2e` |
| `probes/tmst_type_18.f32` | 768000 | `08fd26bfe9743d4e211ee64600e0682432de01d96b2dead9eaceb2a634758662` |
| `probes/xtc_ref_AID8.f32` | 768000 | `5af856beccb8ecc98b9ff08b6e5c49782e7a6269b742651ece32abfbe5a90941` |
| `probes/xtc_ref_AID37.f32` | 768000 | `3b4da54ba78bb5561a64e7bc4551664b81a49b915d01f549fba86be4c8b642a1` |
| `probes/cfrk_os1_imp.f32` | 768000 | `92921a288b56b0c8ede08935acb3bb5a9313b51e2277f979d905daac6428bf2d` |
| `probes/cfrk_os3_imp.f32` | 768000 | `c5cec65a642b316a034ee1b1ea1ce56f7ed70a5e83f23b38af68508846ffd503` |
| `probes/cfrk_flav2_ramp.f32` | 384000 | `61d5b1a7e9c55985e71be8bed45ac9836b040559e45601c6ac556104f3c97a7d` |
