#![allow(dead_code)]
#[path = "/Users/user/gravity/beatdropd/src/config.rs"]
mod config;
mod dsp;
#[path = "/Users/user/gravity/beatdropd/src/excursion.rs"]
mod excursion;
#[path = "/Users/user/gravity/beatdropd/src/lease.rs"]
mod lease;
#[path = "/Users/user/gravity/beatdropd/src/safety.rs"]
mod safety;
#[path = "/Users/user/gravity/beatdropd/src/thermal.rs"]
mod thermal;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use config::{ExpectedHashEntry, HardwareIdentity, load_and_verify_config, sha256_hex};
use dsp::SpeakerPipeline;
use safety::SafetyEngine;

#[repr(C)]
struct TortureGenState {
    rng: u64,
    b0: f64, b1: f64, b2: f64, b3: f64, b4: f64, b5: f64, b6: f64,
    ph_chirp: f64,
    ph_anti: f64,
    ph_sub: f64,
    ph_infra: f64,
}

#[repr(C)]
struct DriverPhysics {
    name: *const std::ffi::c_char,
    vfs: f64, rdc: f64, rpar: f64,
    bl: f64, mms: f64, rms: f64, kms: f64,
    xmax: f64, vlim: f64,
    r_coil: f64, tau_coil: f64, r_mag: f64, tau_mag: f64,
    t_amb: f64, alpha_20c: f64,
    xb0: f64, xb1: f64, xb2: f64, xa1: f64, xa2: f64,
    vb0: f64, vb1: f64, vb2: f64, va1: f64, va2: f64,
    xz1: f64, xz2: f64,
    vz1: f64, vz2: f64,
    dt_coil_cold: f64, dt_mag_cold: f64,
    dt_coil_hot: f64, dt_mag_hot: f64,
    sum_in_sq: f64, sum_out_sq: f64, sum_p_cold: f64, sum_p_hot: f64,
    max_abs_out: f64, max_abs_x: f64, max_abs_v: f64,
    acc_n: u32,
}

#[repr(C)]
#[derive(Default)]
struct DriverSecStats {
    in_rms: f64,
    out_rms: f64,
    out_peak: f64,
    gain_db: f64,
    p_cold_w: f64,
    p_hot_w: f64,
    tc_cold: f64,
    tm_cold: f64,
    tc_hot: f64,
    tm_hot: f64,
    x_pct_xmax: f64,
    v_peak_ms: f64,
}

unsafe extern "C" {
    fn ffi_torture_gen_init(st: *mut TortureGenState);
    fn ffi_torture_fill_block(st: *mut TortureGenState, sample_idx: u64, n_frames: u32, out_l: *mut f32, out_r: *mut f32);
    fn ffi_init_aid37_drivers(drv: *mut DriverPhysics);
    fn ffi_driver_physics_step_block(d: *mut DriverPhysics, in_pcm: *const f32, out_pcm: *const f32, n: u32);
    fn ffi_driver_physics_flush_sec(d: *mut DriverPhysics, out: *mut DriverSecStats);
    fn ffi_torture_phase_for_sec(sec: i32) -> i32;
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: {} <full_aid37|safety_aid37> <AID37.json> <out.csv> [seconds=3600]", args[0]);
        std::process::exit(1);
    }
    let mode = &args[1];
    let cfg_path = Path::new(&args[2]);
    let csv_path = Path::new(&args[3]);
    let total_secs: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(3600);
    let is_full = mode == "full_aid37";

    let raw_json = std::fs::read(cfg_path).expect("read config");
    let hash = sha256_hex(&raw_json);
    let leaked: &'static str = Box::leak(hash.into_boxed_str());
    let hw = HardwareIdentity { acoustic_id: 37, speaker_id: None, spts: Vec::new() };
    let allow = [ExpectedHashEntry {
        acoustic_id: 37,
        speaker_id: None,
        sha256_allowlist: Box::leak(Box::new([leaked])),
    }];
    let cfg = load_and_verify_config(cfg_path, &hw, &allow).expect("verify config");

    let mut pipeline = if is_full { Some(SpeakerPipeline::new(&cfg).expect("pipeline")) } else { None };
    let mut safety = if !is_full { Some(SafetyEngine::new(&cfg.safety, 48_000).expect("safety")) } else { None };

    let mut tgen = TortureGenState {
        rng: 0, b0: 0.0, b1: 0.0, b2: 0.0, b3: 0.0, b4: 0.0, b5: 0.0, b6: 0.0,
        ph_chirp: 0.0, ph_anti: 0.0, ph_sub: 0.0, ph_infra: 0.0,
    };
    let mut drv: [DriverPhysics; 4] = unsafe { std::mem::zeroed() };
    unsafe {
        ffi_torture_gen_init(&mut tgen);
        ffi_init_aid37_drivers(drv.as_mut_ptr());
    }

    let mut out = BufWriter::new(File::create(csv_path).expect("create csv"));
    write!(out, "sec,phase,bd_max_tc,bd_min_th_gain").unwrap();
    for c in 0..4 {
        write!(out, ",in_rms_{c},out_rms_{c},out_pk_{c},gain_db_{c},p_cold_{c},p_hot_{c},tc_cold_{c},tm_cold_{c},tc_hot_{c},tm_hot_{c},x_pct_{c},v_pk_{c}").unwrap();
    }
    writeln!(out).unwrap();

    const BS: usize = 512;
    let mut in_l = vec![0.0_f32; BS];
    let mut in_r = vec![0.0_f32; BS];
    let mut pre_lsm: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0_f32; BS]).collect();
    let mut post_lsm: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0_f32; BS]).collect();

    let t0 = Instant::now();
    let total_frames = total_secs * 48_000;
    let mut pos: u64 = 0;
    let mut cur_sec: i32 = 0;
    let mut sec_frames: u32 = 0;

    while pos < total_frames {
        let mut nf = ((total_frames - pos).min(BS as u64)) as usize;
        let rem_sec = (48_000 - sec_frames) as usize;
        if nf > rem_sec { nf = rem_sec; }

        unsafe {
            ffi_torture_fill_block(&mut tgen, pos, nf as u32, in_l.as_mut_ptr(), in_r.as_mut_ptr());
        }

        if let Some(ref mut pipe) = pipeline {
            let mut slices: Vec<&mut [f32]> = post_lsm.iter_mut().map(|v| &mut v[..nf]).collect();
            let mut tap_cb = |stage: &'static str, chans: &[&[f32]]| {
                if stage == "09_ControlFreak" && chans.len() == 4 {
                    for c in 0..4 {
                        pre_lsm[c][..nf].copy_from_slice(&chans[c][..nf]);
                    }
                }
            };
            pipe.process_block_with_taps(&in_l[..nf], &in_r[..nf], &mut slices, 1.0, None, Some(&mut tap_cb));
        } else if let Some(ref mut saf) = safety {
            pre_lsm[0][..nf].copy_from_slice(&in_l[..nf]);
            pre_lsm[1][..nf].copy_from_slice(&in_r[..nf]);
            pre_lsm[2][..nf].copy_from_slice(&in_l[..nf]);
            pre_lsm[3][..nf].copy_from_slice(&in_r[..nf]);
            for c in 0..4 {
                post_lsm[c][..nf].copy_from_slice(&pre_lsm[c][..nf]);
            }
            let mut slices: Vec<&mut [f32]> = post_lsm.iter_mut().map(|v| &mut v[..nf]).collect();
            saf.process_planar(&mut slices, None);
        }

        for c in 0..4 {
            unsafe {
                ffi_driver_physics_step_block(&mut drv[c], pre_lsm[c].as_ptr(), post_lsm[c].as_ptr(), nf as u32);
            }
        }

        pos += nf as u64;
        sec_frames += nf as u32;
        if sec_frames == 48_000 {
            let ph = unsafe { ffi_torture_phase_for_sec(cur_sec) };
            let (bd_max_tc, bd_min_th_g) = if let Some(ref saf) = safety {
                let tel = saf.telemetry();
                let mt = tel.iter().map(|t| t.thermal.temp_coil_c).fold(0.0_f64, f64::max);
                let mg = tel.iter().map(|t| t.thermal_gain).fold(1.0_f64, f64::min);
                (mt, mg)
            } else {
                (0.0, 1.0)
            };
            write!(out, "{},{},{:.2},{:.5}", cur_sec + 1, ph, bd_max_tc, bd_min_th_g).unwrap();
            for c in 0..4 {
                let mut st = DriverSecStats::default();
                unsafe { ffi_driver_physics_flush_sec(&mut drv[c], &mut st); }
                write!(
                    out,
                    ",{:.5},{:.5},{:.5},{:.3},{:.4},{:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{:.4}",
                    st.in_rms, st.out_rms, st.out_peak, st.gain_db,
                    st.p_cold_w, st.p_hot_w,
                    st.tc_cold, st.tm_cold, st.tc_hot, st.tm_hot,
                    st.x_pct_xmax, st.v_peak_ms
                ).unwrap();
            }
            writeln!(out).unwrap();
            cur_sec += 1;
            sec_frames = 0;
        }
    }
    out.flush().unwrap();
    let wall = t0.elapsed().as_secs_f64();
    eprintln!(
        "[DONE] beatdropd_{mode} {total_secs}s in {wall:.2}s wall ({:.1}x realtime) -> {}",
        (total_secs as f64) / wall,
        csv_path.display()
    );
}
