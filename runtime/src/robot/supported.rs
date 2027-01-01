//! One attended walking experiment. No general arming permission is changed.
use super::{Mock, Real, RobotBackend, Snapshot};
use crate::{
    agent::{Agent, Mode},
    config::{Contract, Hardware, Joints, LEGS, PERIOD, ROLES, Units, digest},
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

const MANIFEST: &str = "f05214019682ff265dddf669b355a86f5f7a98d6d6a3e7512a918f7b4a5d0eb7";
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

pub const ZERO_TICKS: usize = 250;

/// The only allowed path outside the model is from the sampled pose toward
/// calibrated zero. Interpolate in encoder units so arming never jumps to a limit.
pub struct ZeroRamp<'a> {
    hardware: &'a Hardware,
    initial: Units,
    zero: Units,
    step: u16,
}

impl<'a> ZeroRamp<'a> {
    pub fn from_snapshot(h: &'a Hardware, c: &Contract, snapshot: &Snapshot) -> Result<Self> {
        let mut initial = [0; 19];
        if let Some(d) = &snapshot.hardware {
            for m in h.buses.iter().flatten() {
                let f = d.servos[m.index];
                let raw = f.position.context("missing initial encoder")?;
                let [lo, hi] = f.travel_units.context("missing installed servo limits")?;
                ensure!(
                    (lo..=hi).contains(&raw) && lo <= m.low && m.high <= hi && hi <= 1000,
                    "ID {} measured {raw} outside verified servo travel {lo}–{hi}",
                    m.id
                );
                initial[m.index] = raw;
            }
        } else {
            // Dry runs use the mock's in-range pose.
            initial = h.units(snapshot.observation.joint_position_rad)?;
        }
        Self::new(h, c, initial)
    }

    pub fn new(h: &'a Hardware, c: &Contract, initial: Units) -> Result<Self> {
        let zero = h.units([0.; 21])?;
        let step = (c.max_target_step_rad / c.command_resolution_rad).round() as u16;
        for m in h.buses.iter().flatten() {
            let i = m.index;
            ensure!(
                initial[i] <= 1000 && zero[i] == m.zero.round_ties_even() as u16,
                "invalid electrical start or calibrated zero on ID {}",
                m.id
            );
            let max_delta = initial[i].abs_diff(zero[i]).div_ceil(ZERO_TICKS as u16);
            ensure!(
                max_delta as f64 * c.command_resolution_rad <= c.max_target_step_rad + 1e-7,
                "zero ramp exceeds slew limit on ID {}",
                m.id
            );
        }
        Ok(Self {
            hardware: h,
            initial,
            zero,
            step,
        })
    }

    // Step 0 holds the live position. Steps 1..=250 move monotonically to zero.
    pub fn point(&self, step: usize) -> (Joints, Units) {
        let n = step.min(ZERO_TICKS);
        let mut target = [0.; 21];
        let units: Units = std::array::from_fn(|i| {
            let weighted = self.initial[i] as usize * (ZERO_TICKS - n) + self.zero[i] as usize * n;
            ((weighted + ZERO_TICKS / 2) / ZERO_TICKS) as u16
        });
        for m in self.hardware.buses.iter().flatten() {
            target[m.index] = m.radians(units[m.index]);
        }
        (target, units)
    }

    pub fn command(&self, step: usize, snapshot: &Snapshot, start: f64) -> super::ValidatedCommand {
        let (target, units) = self.point(step);
        super::timed_command(
            Some(self.hardware),
            snapshot,
            target,
            Some(units),
            start,
            step > 0,
            self.step,
        )
    }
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
    fn measured_zero_ramp_preserves_the_real_knee_at_arming() -> Result<()> {
        let (c, mut h, mut s) = setup();
        let knee = &mut h.buses[1][3];
        knee.id = 23;
        knee.zero = 525.;
        knee.high = 525;
        knee.low = 150;
        knee.scale = -c.command_resolution_rad;
        for f in &mut s.hardware.as_mut().unwrap().servos {
            f.travel_units = Some([0, 1000]);
        }
        s.hardware.as_mut().unwrap().servos[16].position = Some(542);
        let ramp = ZeroRamp::from_snapshot(&h, &c, &s)?;
        let hold = ramp.command(0, &s, 10.);
        assert_eq!(hold.units().unwrap()[16], 542);
        assert!(hold.target()[16] < 0.);
        assert!(hold.walk.is_none());
        assert!(ramp.command(1, &s, 10.).walk.is_some());
        assert_eq!(ramp.point(125).1[16], 534);
        assert_eq!(ramp.point(ZERO_TICKS).1[16], 525);
        assert!(
            super::super::validate_command(&c, Some(&h), &s, [0.; 21], hold.target(), 10., true)
                .is_err()
        );
        s.hardware.as_mut().unwrap().servos[16].travel_units = Some([0, 530]);
        assert!(ZeroRamp::from_snapshot(&h, &c, &s).is_err());
        Ok(())
    }

    #[test]
    fn both_sides_of_model_limits_home_without_overshoot() -> Result<()> {
        let (c, h, _) = setup();
        for start in [0, 1, 300, 500, 800, 999, 1000] {
            let ramp = ZeroRamp::new(&h, &c, [start; 19])?;
            let mut previous = start;
            for n in 0..=ZERO_TICKS {
                let units = ramp.point(n).1;
                assert_eq!(units, [units[0]; 19]);
                assert!((previous.min(500)..=previous.max(500)).contains(&units[0]));
                assert!(previous.abs_diff(units[0]) <= 2);
                previous = units[0];
            }
            assert_eq!(previous, 500);
        }
        assert!(ZeroRamp::new(&h, &c, [1001; 19]).is_err());
        Ok(())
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
        "supported walk requires reviewed +120.01M recovery bundle"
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
        println!("WR2 recovery v0.44.0, checkpoint 000120010752 (foot clearance).");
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
