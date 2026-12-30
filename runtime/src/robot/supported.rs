//! One attended walking experiment. No general arming permission is changed.
use super::{Mock, Real, RobotBackend, Snapshot, check_snapshot, delivery};
use crate::{
    agent::{Agent, Mode},
    config::{Contract, Hardware, Joints, LEGS, PERIOD, ROLES, digest},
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

/// The same sample can appear in many ticks and delivery polls.
#[derive(Default)]
pub struct WalkMonitor {
    last_voltage: [Option<f64>; 19],
    waiting_since: Option<f64>,
    warned_limit: [bool; 19],
}

impl WalkMonitor {
    // Walk::step already bounds requests and slew. Report the first intervention
    // per joint, excluding differences due only to encoder rounding.
    pub fn report_limits(
        &mut self,
        c: &Contract,
        tick: usize,
        requested: Joints,
        target: Joints,
        mut emit: impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        let quantized = c.quantize(requested);
        for i in LEGS {
            if !self.warned_limit[i]
                && (requested[i] < c.lower_rad[i]
                    || requested[i] > c.upper_rad[i]
                    || (quantized[i] - target[i]).abs() > 1e-6)
            {
                self.warned_limit[i] = true;
                emit(
                    json!({"event":"walk_warning","kind":"target_limited","tick":tick,
                    "joint":c.actuator_names[i],"requested_rad":requested[i],"target_rad":target[i],
                    "reason":format!("Tick {tick} limited {} request from {:.2}° to {:.2}°.",
                        c.actuator_names[i], requested[i].to_degrees(), target[i].to_degrees())}),
                )?;
            }
        }
        Ok(())
    }

    // Never advance the policy or post another command using a late sample.
    // Workers continue polling and enforce the original submission watchdog.
    pub fn read(
        &mut self,
        mut snapshot: impl FnMut() -> Result<Snapshot>,
        h: &Hardware,
        c: &Contract,
        mut emit: impl FnMut(Value) -> Result<()>,
    ) -> Result<Snapshot> {
        loop {
            let feedback = snapshot()?;
            if self.check(&feedback, h, c, &mut emit)? {
                return Ok(feedback);
            }
            std::thread::sleep(std::time::Duration::from_micros(500));
        }
    }

    fn check(
        &mut self,
        feedback: &Snapshot,
        h: &Hardware,
        c: &Contract,
        mut emit: impl FnMut(Value) -> Result<()>,
    ) -> Result<bool> {
        let delay = super::feedback_delay(feedback, Some(h), c, true, false)?;
        let data = feedback
            .hardware
            .as_ref()
            .context("missing walk feedback")?;
        let now = feedback.observation_time_s;
        if let Some(start) = self.waiting_since {
            ensure!(
                now < start + h.timing.command_timeout_s,
                "feedback recovery exceeded command watchdog"
            );
        }
        if let Some(reason) = delay {
            if self.waiting_since.is_none() {
                self.waiting_since = Some(now);
                emit(
                    json!({"event":"walk_warning","kind":"feedback","time_s":now,
                    "reason":format!("{reason}. Waiting for fresh feedback.")}),
                )?;
            }
        } else {
            self.waiting_since = None;
        }
        for (bus, motors) in ROLES.iter().zip(&h.buses) {
            for m in motors {
                let f = &data.servos[m.index];
                let stamp = f.health_s[1];
                if self.last_voltage[m.index] == Some(stamp) {
                    continue;
                }
                let mv = f.health[1];
                let stale =
                    mv.is_none() || feedback.observation_time_s - stamp > h.timing.max_health_age_s;
                let nominal = mv.is_some_and(|v| {
                    (c.voltage_range_v[0]..=c.voltage_range_v[1]).contains(&(v as f32 / 1000.))
                });
                let outside = f
                    .voltage_limits_mv
                    .zip(mv)
                    .map(|([low, high], v)| !(low..=high).contains(&v));
                if stale || !nominal || outside == Some(true) {
                    emit(json!({"event":"voltage_warning","bus":bus,"id":m.id,
                        "joint":c.actuator_names[m.index],"millivolts":mv,
                        "sample_s":mv.map(|_|stamp),"time_s":feedback.observation_time_s,
                        "nominal_v":c.voltage_range_v,"eeprom_mv":f.voltage_limits_mv,
                        "outside_eeprom":outside,"stale_or_missing":stale}))?;
                    self.last_voltage[m.index] = Some(stamp);
                }
            }
        }
        Ok(self.waiting_since.is_none())
    }
}

// Wait outside the next tick's read/inference budget. Keep checking live
// feedback while the owners finish, and never queue another pose behind it.
pub fn wait_for_delivery(
    mut snapshot: impl FnMut() -> Result<Snapshot>,
    sequence: u64,
    submitted: f64,
    h: &Hardware,
    c: &Contract,
    monitor: &mut WalkMonitor,
    mut emit: impl FnMut(Value) -> Result<()>,
) -> Result<()> {
    let mut warned = [false; 3];
    loop {
        let feedback = snapshot()?;
        let fresh = monitor.check(&feedback, h, c, &mut emit)?;
        let boards = feedback.hardware.context("missing bus feedback")?.delivery;
        // Publication is atomic. A finished peer has the exact submission time
        // even if the delayed board has yet to return a completion record.
        let posted = boards
            .iter()
            .flatten()
            .find(|d| d.sequence == sequence)
            .map_or(submitted, |d| d.submit_s);
        let mut complete = true;
        for (b, delivery) in boards.iter().enumerate() {
            ensure!(
                delivery.is_none_or(|d| d.sequence <= sequence),
                "unexpected delivery sequence"
            );
            let done = delivery.filter(|d| d.sequence == sequence);
            complete &= done.is_some();
            let end = done.map_or(feedback.observation_time_s, |d| d.finish_s);
            if !warned[b] && end >= posted + 2. * PERIOD {
                emit(json!({"event":"delivery_warning","bus":ROLES[b],
                    "sequence":sequence,"age_ms":(end-posted)*1000.,"completed":done.is_some(),
                    "time_s":feedback.observation_time_s}))?;
                warned[b] = true;
            }
            ensure!(
                end < posted + h.timing.command_timeout_s,
                "{} command watchdog expired",
                ROLES[b]
            );
        }
        if complete && fresh {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_micros(500));
    }
}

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
            && report["ticks"].as_array().is_some_and(|a| a.len() >= 170),
        "missing successful Rust delivery and release"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robot::safety_tests::setup;
    use crate::worker::Delivery;

    #[test]
    fn delayed_feedback_warns_once_and_only_returns_the_fresh_sample() -> Result<()> {
        let (c, mut h, fresh) = setup();
        h.timing
            .max_position_age_s
            .insert("upper_body".into(), 0.25);
        for source in ["right_leg", "upper_body", "imu"] {
            let mut late = fresh;
            let d = late.hardware.as_mut().unwrap();
            match source {
                "right_leg" => d.servos[17].position_s = 9.89972,
                "upper_body" => d.servos[0].position_s = 9.749,
                _ => d.imu.gyro_s = 9.949,
            }
            let mut samples = [late, late, fresh].into_iter();
            let mut warnings = Vec::new();
            WalkMonitor::default().read(
                || samples.next().context("missed recovery"),
                &h,
                &c,
                |event| {
                    warnings.push(event);
                    Ok(())
                },
            )?;
            assert!(samples.next().is_none());
            assert_eq!(warnings.len(), 1);
            assert_eq!(warnings[0]["kind"], "feedback");
            assert!(
                warnings[0]["reason"]
                    .as_str()
                    .unwrap()
                    .to_lowercase()
                    .contains(source)
            );
        }
        Ok(())
    }

    #[test]
    fn stale_encoder_during_delivery_does_not_hide_a_hardware_fault() -> Result<()> {
        let (c, h, mut s) = setup();
        s.hardware.as_mut().unwrap().servos[17].position_s = 9.89972;
        let mut monitor = WalkMonitor::default();
        assert!(!monitor.check(&s, &h, &c, |_| Ok(()))?);
        for (field, value, reason) in [(0, 80, "overtemperature"), (2, 0, "unexpected torque")] {
            let mut bad = s;
            bad.hardware.as_mut().unwrap().servos[18].health[field] = Some(value);
            let err = monitor.check(&bad, &h, &c, |_| Ok(())).unwrap_err();
            assert!(err.to_string().contains(reason));
        }
        s.observation_time_s += h.timing.command_timeout_s;
        let err = monitor.check(&s, &h, &c, |_| Ok(())).unwrap_err();
        assert!(err.to_string().contains("watchdog"));
        Ok(())
    }

    #[test]
    fn completed_batch_still_waits_for_the_late_ankle() -> Result<()> {
        let (c, h, mut s) = setup();
        s.hardware.as_mut().unwrap().delivery = [Some(Delivery {
            sequence: 602,
            submit_s: 9.969,
            start_s: 9.970,
            finish_s: 9.998,
            writes: 6,
        }); 3];
        let mut late = s;
        late.hardware.as_mut().unwrap().servos[17].position_s = 9.89972;
        let mut samples = [late, s].into_iter();
        let mut warnings = vec![];
        wait_for_delivery(
            || samples.next().context("missed recovery"),
            602,
            9.969,
            &h,
            &c,
            &mut WalkMonitor::default(),
            |event| {
                warnings.push(event);
                Ok(())
            },
        )?;
        assert!(samples.next().is_none());
        assert_eq!(warnings.len(), 1);
        assert!(
            warnings[0]["reason"]
                .as_str()
                .unwrap()
                .contains("100.28 ms")
        );
        Ok(())
    }

    #[test]
    fn limit_warning_ignores_rounding_and_repeated_clips() -> Result<()> {
        let (c, _, _) = setup();
        let mut monitor = WalkMonitor::default();
        let mut warnings = vec![];
        let mut requested = [0.; 21];
        requested[4] = 0.001;
        requested[13] = 0.2;
        for tick in 600..602 {
            monitor.report_limits(&c, tick, requested, [0.; 21], |e| {
                warnings.push(e);
                Ok(())
            })?;
        }
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0]["joint"], c.actuator_names[13]);
        Ok(())
    }

    #[test]
    fn knee_dip_warns_once_per_reading_during_walk_and_delivery_wait() -> Result<()> {
        let (c, mut h, mut s) = setup();
        let knee = &mut h.buses[1][3];
        knee.id = 23;
        let i = knee.index;
        let hw = s.hardware.as_mut().unwrap();
        hw.startup = crate::worker::Startup::Attended;
        hw.servos[i].voltage_limits_mv = Some([4500, 14000]);
        hw.servos[i].health[1] = Some(8736);
        hw.delivery = [Some(Delivery {
            sequence: 605,
            submit_s: 9.98,
            start_s: 9.981,
            finish_s: 9.99,
            writes: 6,
        }); 3];
        let mut monitor = WalkMonitor::default();
        let mut events = Vec::new();
        wait_for_delivery(
            || Ok(s),
            605,
            9.98,
            &h,
            &c,
            &mut monitor,
            |v| {
                events.push(v);
                Ok(())
            },
        )?;
        monitor.check(&s, &h, &c, |_| panic!("duplicate warning"))?;
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["id"], 23);
        assert_eq!(events[0]["millivolts"], 8736);
        assert_eq!(events[0]["outside_eeprom"], false);
        check_snapshot(&s, Some(&h), &c, true, false)?;
        let f = &mut s.hardware.as_mut().unwrap().servos[i];
        f.health_s[1] = 9.9;
        f.health[1] = Some(12700);
        monitor.check(&s, &h, &c, |v| {
            events.push(v);
            Ok(())
        })?;
        assert_eq!(events.len(), 2);
        Ok(())
    }

    #[test]
    fn attended_voltage_is_diagnostic_even_outside_eeprom_limits() {
        let (c, h, mut s) = setup();
        s.hardware.as_mut().unwrap().startup = crate::worker::Startup::Attended;
        for mv in [Some(4499), Some(14001), None] {
            let f = &mut s.hardware.as_mut().unwrap().servos[13];
            f.voltage_limits_mv = Some([4500, 14000]);
            f.health[1] = mv;
            f.health_s[1] = 0.;
            let mut warnings = vec![];
            WalkMonitor::default()
                .check(&s, &h, &c, |v| {
                    warnings.push(v);
                    Ok(())
                })
                .unwrap();
            assert_eq!(warnings.len(), 1);
            assert_eq!(warnings[0]["millivolts"], json!(mv));
            assert_eq!(warnings[0]["outside_eeprom"], json!(mv.map(|_| true)));
            assert_eq!(warnings[0]["stale_or_missing"], true);
            // The unarmed preflight check applies the same diagnostic policy.
            let mut idle = s;
            for f in &mut idle.hardware.as_mut().unwrap().servos {
                f.health[2] = Some(0);
            }
            check_snapshot(&idle, Some(&h), &c, false, false).unwrap();
        }
        s.hardware.as_mut().unwrap().servos[13].health = [Some(30), Some(8736), Some(0)];
        let err = WalkMonitor::default()
            .check(&s, &h, &c, |_| Ok(()))
            .unwrap_err();
        assert!(err.to_string().contains("unexpected torque"));
    }

    #[test]
    fn walk_warns_once_and_resumes_after_right_leg_completes() -> Result<()> {
        let (c, h, mut snapshot) = setup();
        let batch = Delivery {
            sequence: 601,
            submit_s: 10.,
            start_s: 10.001,
            finish_s: 10.005,
            writes: 6,
        };
        let mut times = [10.02, 10.040124, 10.042, 10.046].into_iter();
        let mut events = vec![];
        wait_for_delivery(
            || {
                let now = times.next().context("waited beyond recovery")?;
                snapshot.observation_time_s = now;
                let d = snapshot.hardware.as_mut().unwrap();
                d.imu.quaternion_s = now;
                d.imu.gyro_s = now;
                let right = if now < 10.045 {
                    Delivery {
                        sequence: 600,
                        ..batch
                    }
                } else {
                    Delivery {
                        finish_s: 10.045,
                        ..batch
                    }
                };
                d.delivery = [Some(batch), Some(right), Some(batch)];
                Ok(snapshot)
            },
            601,
            10.0002,
            &h,
            &c,
            &mut WalkMonitor::default(),
            |e| {
                events.push(e);
                Ok(())
            },
        )?;
        assert_eq!(times.next(), None);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["bus"], "right_leg");
        assert_eq!(events[0]["sequence"], 601);
        assert!((events[0]["age_ms"].as_f64().unwrap() - 40.124).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn waiting_keeps_the_watchdog_and_live_feedback_checks() {
        let (c, h, mut snapshot) = setup();
        let wait = |s| {
            wait_for_delivery(
                || Ok(s),
                0,
                9.9,
                &h,
                &c,
                &mut WalkMonitor::default(),
                |_| Ok(()),
            )
            .unwrap_err()
            .to_string()
        };
        assert!(wait(snapshot).contains("watchdog"));
        snapshot.hardware.as_mut().unwrap().servos[13].health[2] = Some(0);
        assert!(wait(snapshot).contains("unexpected torque"));
    }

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
        let mut real = Real::connect(
            &h,
            &agent.policy.c,
            origin,
            stop.clone(),
            super::Startup::Attended,
        )?;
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
                "Preflight finished. Fit overhead fall arrest, clear all limbs and the walkway, keep cutoff in reach."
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
            let s = real
                .snapshot()
                .context("live feedback after WALK, before torque enable")?;
            check_snapshot(&s, Some(&h), &agent.policy.c, false, false)
                .context("live check after WALK, before torque enable")?;
            real.imu.record();
            real.buses.begin_supported_walk(TOTAL);
            real.walk_ready = true;
            attempted = true;
            agent.run(&mut real)
        })();
        if !attempted {
            real.close(false)?;
        }
        let off = real.buses.verified_off();
        let released = attempted && off.iter().all(|v| *v);
        if !attempted {
            eprintln!("No arming attempted. No walking targets were sent.");
        } else if released {
            println!("All 19 servos verified torque OFF.");
        } else if attempted {
            eprintln!(
                "\x1b[33mWARNING TORQUE RELEASE UNVERIFIED. Support WR2 and cut power immediately.\x1b[0m"
            );
        }
        let bus = real.buses.trace();
        if attempted && let Err(error) = &result {
            let reason = bus["worker_fault"].as_str().or(real.imu_fault.as_deref());
            eprintln!(
                "\x1b[33mWARNING Powered motion ended. {}. Saving diagnostics.\x1b[0m",
                reason
                    .map(str::to_owned)
                    .unwrap_or_else(|| error.to_string())
            );
        }
        let file = fs::File::create_new(path.with_file_name("capture.json"))?;
        let mut w = io::BufWriter::new(file);
        serde_json::to_writer(
            &mut w,
            &json!({"actor_manifest":MANIFEST,"time_s":origin.elapsed().as_secs_f64(),
            "error":result.as_ref().err().map(|e|format!("{e:#}")),"arm_requested":attempted,
            "release_verified":released,"verified_off":off,"bus":bus,
            "imu_fault":real.imu_fault,"imu":real.imu.take_trace()}),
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
