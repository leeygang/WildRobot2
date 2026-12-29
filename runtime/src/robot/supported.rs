//! One attended walking experiment. No general arming permission is changed.
use super::{Mock, Real, RobotBackend, Snapshot, check_snapshot, delivery};
use crate::{
    agent::{Agent, Mode},
    config::{Contract, Hardware, Joints, LEGS, digest},
    imu::SpiConfig,
    policy::Walk,
    telemetry::Log,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Write},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

const MANIFEST: &str = "4143e5c257d71d5eb2cead121e084be8be8232c415547a6efc4870ff378637d8";
pub const PREP: usize = 600;
pub const WALK: usize = 240;
pub const TOTAL: usize = PREP + WALK + 25 + 100;

pub fn expected(index: usize, c: &Contract) -> (&'static str, [f32; 3]) {
    let stage = match index {
        0..250 => "zero",
        250..300 => "zero_hold",
        300..450 => "prepare",
        450..600 => "stand",
        600..840 => "walk",
        840..865 => "return_stand",
        _ => "hold_stand",
    };
    (
        stage,
        if stage == "walk" {
            [(0.06 * c.normalization_scale) as f32, 0., 0.]
        } else {
            [0.; 3]
        },
    )
}

pub fn prepare(c: &Contract, start: Joints, home: Joints, index: usize) -> (&'static str, Joints) {
    let (q, t) = if index < 300 {
        (start, 1. - ((index + 1).min(250) as f32 / 250.))
    } else {
        (home, (index - 299).min(150) as f32 / 150.)
    };
    (expected(index, c).0, c.quantize(q.map(|x| x * t)))
}

// Check the last half second of each hold, before advancing to the next motion.
#[derive(Default)]
pub struct Stationary {
    sum_sq: f32,
    stamp: [f64; 19],
    seen: [usize; 19],
    error: [[u16; 3]; 19],
}
impl Stationary {
    pub fn check(&mut self, i: usize, feedback: &Snapshot, h: &Hardware) -> Result<()> {
        let (end, pose) = match i {
            275..300 => (300, [0.; 21]),
            575..600 => (600, h.standing),
            _ => return Ok(()),
        };
        let servos = feedback.hardware.context("missing servo feedback")?.servos;
        let units = h.units(pose)?;
        self.sum_sq += feedback
            .observation
            .gyro_rad_s
            .iter()
            .map(|g| g * g)
            .sum::<f32>();
        for m in h.buses.iter().flatten() {
            let j = m.index;
            let f = servos[j];
            if f.position_s > self.stamp[j] {
                self.stamp[j] = f.position_s;
                self.error[j][self.seen[j] % 3] =
                    f.position.context("missing encoder")?.abs_diff(units[j]);
                self.seen[j] += 1;
            }
            if i + 1 == end {
                let limit = if LEGS.contains(&j) { 15 } else { 5 };
                let mut errors = self.error[j];
                errors.sort_unstable();
                ensure!(
                    self.seen[j] >= 3 && errors[1] <= limit && errors[2] <= 15,
                    "ID {} did not settle before tick {end}, errors {errors:?} units",
                    m.id
                );
            }
        }
        if i + 1 == end {
            let rms = (self.sum_sq / 25.).sqrt();
            ensure!(
                rms <= 0.10,
                "torso still moving before tick {end}, gyro RMS {rms} rad/s"
            );
            *self = Self::default();
        }
        Ok(())
    }
}

fn evidence(dir: &Path, config: &Path) -> Result<()> {
    let report: Value = serde_json::from_slice(&fs::read(dir.join("delivery.json"))?)?;
    let hashes = fs::read_to_string(dir.join("hashes"))?;
    let binary = digest(&fs::read(std::env::current_exe()?)?);
    ensure!(
        hashes.split_whitespace().next() == Some(binary.as_str())
            && digest(&fs::read(dir.join("bundle-manifest.json"))?) == MANIFEST
            && fs::read(dir.join("motors.yml"))? == fs::read(config)?,
        "delivery binary, actor or calibration changed"
    );
    ensure!(
        report["passed"] == true
            && report["all_torque_enabled"] == true
            && report["release_verified"] == true
            && report["verified_off"] == json!(vec![true; 19])
            && report["settled"].as_array().is_some_and(|a| a.len() == 3)
            && report["preflight"]
                .as_array()
                .is_some_and(|a| a.len() == 1500)
            && report["ticks"].as_array().is_some_and(|a| a.len() >= 170),
        "missing successful Rust delivery and release"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robot::safety_tests::setup;

    #[test]
    fn fixed_motion_and_actor_window() {
        let (c, _, _) = setup();
        let home = c.quantize(c.observation_home_rad);
        assert_eq!(prepare(&c, home, home, 249).1, [0.; 21]);
        assert_eq!(prepare(&c, home, home, 299).1, [0.; 21]);
        assert_eq!(prepare(&c, home, home, 449).1, home);
        assert_eq!(prepare(&c, home, home, 599).1, home);
        for (i, state) in [
            (0, "zero"),
            (250, "zero_hold"),
            (300, "prepare"),
            (450, "stand"),
            (600, "walk"),
            (840, "return_stand"),
            (865, "hold_stand"),
        ] {
            assert_eq!(expected(i, &c).0, state);
        }
        assert_eq!(
            (0..TOTAL).filter(|i| expected(*i, &c).1[0] > 0.).count(),
            WALK
        );
    }

    #[test]
    fn settle_requires_distinct_positions_and_low_gyro() {
        let (_, h, s) = setup();
        for (frozen, moving) in [(true, false), (false, true), (false, false)] {
            let mut gate = Stationary::default();
            let mut snap = s;
            let status = (275..300).try_for_each(|i| {
                for f in &mut snap.hardware.as_mut().unwrap().servos {
                    if !frozen {
                        f.position_s += 0.02;
                    }
                }
                if moving {
                    snap.observation.gyro_rad_s = [0., 0.2, 0.];
                }
                gate.check(i, &snap, &h)
            });
            assert_eq!(status.is_ok(), !frozen && !moving);
        }
    }
}

pub fn run(
    c: Contract,
    model: &[u8],
    bundle: &Path,
    config: &Path,
    path: &Path,
    proof: Option<&Path>,
    stop: Arc<AtomicBool>,
) -> Result<()> {
    ensure!(
        digest(&fs::read(bundle.join("manifest.json"))?) == MANIFEST && c.zero_phase_at_rest(),
        "supported walk requires reviewed +186.68M bundle"
    );
    let h = Hardware::load(config, &c)?;
    ensure!(
        config.with_file_name("standing_pose.json").is_file()
            && h.units(h.standing)? == h.units(c.observation_home_rad)?
            && matches!(h.spi, SpiConfig::Icm { .. })
            && h.imu.calibrated(h.spi)
            && h.timing.max_tilt_rad <= 0.5,
        "expected calibrated ICM, saved training stance and reviewed tilt limit"
    );
    let home = h.standing;
    let command = expected(PREP, &c).1;
    let policy = Walk::new(c, model, 0, 1)?;
    let log = Log::open(path, proof.map(|_| &h))?;
    let origin = Instant::now();
    let mut agent = Agent {
        policy,
        command,
        mode: Mode::SupportedWalk,
        steps: WALK,
        home,
        hardware: Some(&h),
        realtime: proof.is_some(),
        origin,
        stop: &stop,
        log: &log,
    };
    let result = if let Some(dir) = proof {
        evidence(dir, config)?;
        let mut real = Real::connect(&h, &agent.policy.c, origin, stop.clone(), false)?;
        let mut attempted = false;
        let result = (|| -> Result<()> {
            delivery::walk_preflight(
                &mut real,
                &mut agent.policy,
                &stop,
                command,
                &path.with_file_name("preflight.json"),
            )?;
            println!(
                "Torque OFF. Fit overhead fall arrest, clear all limbs and the walkway, keep cutoff in reach."
            );
            println!(
                "All 19 servos to zero, then standing. Normal tempo, 4.98 cm/s for 4.8 s, return, hold and release."
            );
            print!(
                "Confirm the harness can catch WR2 through release. Type WALK to arm once or Enter to cancel: "
            );
            io::stdout().flush()?;
            let mut answer = String::new();
            io::stdin().read_line(&mut answer)?;
            ensure!(
                answer.trim() == "WALK" && !stop.load(Ordering::Acquire),
                "cancelled before arming"
            );
            real.zero_yaw = None;
            let s = real.snapshot()?;
            check_snapshot(&s, Some(&h), &agent.policy.c, false, false)?;
            real.imu.record();
            real.buses.record(TOTAL);
            real.walk_ready = true;
            attempted = true;
            agent.run(&mut real)
        })();
        if !attempted {
            real.close(false)?;
        }
        let off = real.buses.verified_off();
        let released = attempted && off.iter().all(|v| *v);
        if released {
            println!("All 19 servos verified torque OFF.");
        } else if attempted {
            eprintln!("TORQUE RELEASE UNVERIFIED. Support WR2 and cut power immediately.");
        }
        let file = fs::File::create_new(path.with_file_name("capture.json"))?;
        let mut w = io::BufWriter::new(file);
        serde_json::to_writer(
            &mut w,
            &json!({"actor_manifest":MANIFEST,"time_s":origin.elapsed().as_secs_f64(),
            "error":result.as_ref().err().map(|e|format!("{e:#}")),"arm_requested":attempted,
            "release_verified":released,"verified_off":off,"bus":real.buses.trace(),"imu":real.imu.take_trace()}),
        )?;
        w.flush()?;
        result.and_then(|_| {
            ensure!(released, "unverified torque release");
            Ok(())
        })
    } else {
        agent.run(&mut Mock::new(home))
    };
    let written = log.finish();
    result?;
    written?;
    println!("Session written to {}", path.display());
    Ok(())
}
