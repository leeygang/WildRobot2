//! One attended walking experiment. No general arming permission is changed.
use super::{Mock, Real, RobotBackend, Snapshot};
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
    time::{Instant, SystemTime, UNIX_EPOCH},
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
    late: [bool; 19],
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

    // A delayed bus never gates the next tick. Only a missing common
    // observation requests a hold, and no serial I/O runs on this thread.
    pub fn check(
        &mut self,
        feedback: &Snapshot,
        h: &Hardware,
        c: &Contract,
        mut emit: impl FnMut(Value) -> Result<()>,
    ) -> Result<bool> {
        let delay = super::feedback_delay(feedback, Some(h), c, true, false, true)?;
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
                let stale = now - f.position_s > h.timing.max_position_age_s[*bus];
                if stale != self.late[m.index] {
                    self.late[m.index] = stale;
                    let action = if stale {
                        "encoder late, checking again at dispatch"
                    } else {
                        "feedback recovered"
                    };
                    emit(
                        json!({"event":"walk_warning","kind":"encoder_age","bus":bus,
                        "id":m.id,"stale":stale,"time_s":now,"age_ms":(now-f.position_s)*1000.,
                        "reason":format!("{bus} ID {} {action}.",m.id)}),
                    )?;
                }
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

pub fn check_initial_hold(
    h: &Hardware,
    c: &Contract,
    d: &super::Diagnostics,
    target: Joints,
) -> Result<()> {
    let units = h.units(target)?;
    for m in h.buses.iter().flatten() {
        let i = m.index;
        let measured = d.servos[i].position.context("missing initial encoder")?;
        let delta = measured.abs_diff(units[i]);
        ensure!(
            delta <= 5,
            "{} (ID {}) measured {measured}, initial hold {}, correction {delta} units ({:.2} deg), limit 5. Supported command range {}–{} units. Reposition with servo power off.",
            c.actuator_names[i],
            m.id,
            units[i],
            (delta as f64 * c.command_resolution_rad).to_degrees(),
            m.low,
            m.high
        );
    }
    Ok(())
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
        for (role, motors) in ROLES.iter().zip(&h.buses) {
            for m in motors {
                let j = m.index;
                let f = servos[j];
                if f.position_s > self.stamp[j]
                    && feedback.observation_time_s - f.position_s
                        <= h.timing.max_position_age_s[*role]
                {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robot::{check_snapshot, safety_tests::setup};
    use crate::worker::Delivery;

    #[test]
    fn initial_hold_checks_measured_units_against_nearest_legal_target() -> Result<()> {
        let (c, mut h, s) = setup();
        let knee = &mut h.buses[1][3];
        knee.id = 23;
        knee.zero = 525.;
        knee.high = 525;
        knee.low = 150;
        knee.scale = -c.command_resolution_rad;
        let mut d = s.hardware.unwrap();
        d.servos[16].position = Some(530);
        check_initial_hold(&h, &c, &d, [0.; 21])?;
        d.servos[16].position = Some(531);
        let error = check_initial_hold(&h, &c, &d, [0.; 21]).unwrap_err();
        assert!(error.to_string().contains(
            "right_knee_pitch (ID 23) measured 531, initial hold 525, correction 6 units"
        ));
        // A bent knee already in range can be held far from zero.
        let mut target = [0.; 21];
        d.servos[16].position = Some(480);
        target[16] = h.buses[1][3].radians(480);
        check_initial_hold(&h, &c, &d, target)
    }

    #[test]
    fn one_late_joint_per_bus_does_not_pause_the_actor() -> Result<()> {
        let (c, mut h, fresh) = setup();
        h.timing
            .max_position_age_s
            .insert("upper_body".into(), 0.25);
        let mut late = fresh;
        let d = late.hardware.as_mut().unwrap();
        d.servos[17].position_s = 9.89972;
        d.servos[0].position_s = 9.749;
        let mut monitor = WalkMonitor::default();
        let mut warnings = vec![];
        for sample in [late, late, fresh] {
            assert!(monitor.check(&sample, &h, &c, |v| {
                warnings.push(v);
                Ok(())
            })?);
        }
        assert_eq!(warnings.len(), 4);
        assert!(warnings.iter().all(|w| w["kind"] == "encoder_age"));
        assert_eq!(warnings[0]["stale"], true);
        assert_eq!(warnings[2]["stale"], false);
        Ok(())
    }

    #[test]
    fn common_feedback_loss_yields_until_fresh_without_polling() -> Result<()> {
        let (c, h, fresh) = setup();
        for imu in [true, false] {
            let mut late = fresh;
            let d = late.hardware.as_mut().unwrap();
            if imu {
                d.imu.gyro_s = 9.949;
            } else {
                d.servos[17].position_s = 9.89;
                d.servos[18].position_s = 9.89;
            }
            let mut monitor = WalkMonitor::default();
            assert!(!monitor.check(&late, &h, &c, |_| Ok(()))?);
            assert!(!monitor.check(&late, &h, &c, |_| panic!("duplicate"))?);
            assert!(monitor.check(&fresh, &h, &c, |_| Ok(()))?);
        }
        Ok(())
    }

    #[test]
    fn stale_encoder_during_delivery_does_not_hide_a_hardware_fault() -> Result<()> {
        let (c, h, mut s) = setup();
        s.hardware.as_mut().unwrap().servos[17].position_s = 9.89972;
        let mut monitor = WalkMonitor::default();
        assert!(monitor.check(&s, &h, &c, |_| Ok(()))?);
        for (field, value, reason) in [(0, 80, "overtemperature"), (2, 0, "unexpected torque")] {
            let mut bad = s;
            bad.hardware.as_mut().unwrap().servos[18].health[field] = Some(value);
            let err = monitor.check(&bad, &h, &c, |_| Ok(())).unwrap_err();
            assert!(err.to_string().contains(reason));
        }
        s.observation_time_s += h.timing.command_timeout_s;
        let err = monitor.check(&s, &h, &c, |_| Ok(())).unwrap_err();
        assert!(err.to_string().contains("sustained encoder loss"));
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
    fn knee_dip_warns_once_per_reading_during_walk() -> Result<()> {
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
        monitor.check(&s, &h, &c, |v| {
            events.push(v);
            Ok(())
        })?;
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
    armed: bool,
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
    if armed {
        println!(
            "Servo power ON. Support WR2 and hold still for IMU startup. Residual torque may release."
        );
        println!("Zero → saved stance → 4.8 s walk at 4.98 cm/s → return to stance and release.");
        print!(
            "Confirm the harness can catch WR2 through release. Type WALK to start or Enter to cancel: "
        );
        io::stdout().flush()?;
        let mut answer = String::new();
        io::stdin().read_line(&mut answer)?;
        if answer.trim() != "WALK" || stop.load(Ordering::Acquire) {
            eprintln!("No arming attempted. Walk cancelled.");
            anyhow::bail!("cancelled before opening robot devices");
        }
    }
    let log = Log::open(path, armed.then_some(&h))?;
    let origin = Instant::now();
    let origin_unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|t| t.as_secs_f64());
    let mut agent = Agent {
        policy,
        command,
        mode: Mode::SupportedWalk,
        steps: WALK,
        home,
        hardware: Some(&h),
        realtime: armed,
        origin,
        stop: &stop,
        log: &log,
    };
    let result = if armed {
        let mut real = Real::connect(
            &h,
            &agent.policy.c,
            origin,
            stop.clone(),
            super::Startup::Attended,
        )?;
        let mut result = (|| -> Result<()> {
            real.buses.require_ready()?;
            agent
                .ready(&mut real)
                .context("live check after WALK, before torque enable")?;
            real.imu.record();
            real.buses.begin_supported_walk(TOTAL, log.event_sink());
            real.walk_ready = true;
            agent.run(&mut real)
        })();
        // Agent::run always closes the backend, even on a rejected initial hold.
        if !real.walk_ready
            && let Err(cleanup) = real.close(false)
        {
            result = Err(match result {
                Err(cause) => anyhow::anyhow!("{cause:#}\nCleanup: {cleanup:#}"),
                Ok(()) => cleanup,
            });
        }
        let attempted = real.arm_requested();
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
            "origin_unix_s":origin_unix_s,
            "error":result.as_ref().err().map(|e|format!("{e:#}")),"arm_requested":attempted,
            "startup_findings":real.buses.startup_findings,
            "release_verified":released,"verified_off":off,"bus":bus,"dropped_warnings":log.dropped_warnings(),
            "imu_fault":real.imu_fault,"imu_read_misses":real.imu.read_misses(),"imu":real.imu.take_trace()}),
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
