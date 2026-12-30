//! Attended HTD-45H delivery fixture. Only this fixed trajectory may run
//! before timing qualification. The policy runs for load, never for targets.
use super::{Real, RobotBackend, Snapshot, check_snapshot};
use crate::{
    config::{Contract, Hardware, PERIOD, ROLES, Units},
    imu::{Sample, SpiConfig},
    policy::Walk,
    worker::{Delivery, Feedback},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufWriter, IsTerminal, Write},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

// Same 50 Hz fixture and endpoint rules as wr2.tools.qualify_delivery.
const PREFLIGHT: usize = 1500;
const HOLD: usize = 50;
const TRAVEL: u16 = 10;
const TOLERANCE: u16 = 5;
const RETRIES: usize = 3;

#[derive(Clone, Copy, Serialize, Debug)]
struct Plan {
    measured: Units,
    start: Units,
    out: Units,
}

impl Plan {
    fn make(h: &Hardware, feedback: &[Feedback; 19]) -> Result<Self> {
        let mut p = Self {
            measured: [0; 19],
            start: [0; 19],
            out: [0; 19],
        };
        for m in h.buses.iter().flatten() {
            let i = m.index;
            let raw = feedback[i].position.context("missing position")?;
            ensure!(
                feedback[i].health[2] == Some(0),
                "ID {} torque must be off",
                m.id
            );
            let start = raw.clamp(m.low, m.high);
            ensure!(
                raw.abs_diff(start) <= TOLERANCE,
                "ID {} measured {raw}, nearest hold {start}, legal range {}–{}, correction limit {TOLERANCE} units. Reposition with power off",
                m.id,
                m.low,
                m.high
            );
            let left = start - m.low;
            let right = m.high - start;
            ensure!(left.max(right) >= TRAVEL, "no safe stroke on ID {}", m.id);
            p.measured[i] = raw;
            p.start[i] = start;
            p.out[i] = if right >= left {
                start + TRAVEL
            } else {
                start - TRAVEL
            };
        }
        Ok(p)
    }

    fn confirm(&self, h: &Hardware, c: &Contract, mut next: Self) -> Result<Self> {
        for m in h.buses.iter().flatten() {
            let i = m.index;
            // Only the preview chooses direction. One encoder count across
            // mid-travel must not turn a reviewed +10 stroke into a -10.
            let stroke = i32::from(self.out[i]) - i32::from(self.start[i]);
            let target = i32::from(next.start[i]) + stroke;
            let delta = next.measured[i].abs_diff(self.measured[i]);
            ensure!(
                delta <= TOLERANCE && (i32::from(m.low)..=i32::from(m.high)).contains(&target),
                "{} (ID {}) changed from {} to {} units during countdown (delta {delta}, limit {TOLERANCE}). Previewed stroke {stroke:+} from {} would target {target}, legal range {}–{}",
                c.actuator_names[i],
                m.id,
                self.measured[i],
                next.measured[i],
                next.start[i],
                m.low,
                m.high
            );
            next.out[i] = target as u16;
        }
        Ok(next)
    }

    fn target(&self, offset: u16) -> Units {
        std::array::from_fn(|i| {
            if self.out[i] > self.start[i] {
                self.start[i] + offset
            } else {
                self.start[i] - offset
            }
        })
    }
}

#[derive(Serialize)]
struct Reading {
    tick_s: f64,
    observation_s: f64,
    tilt_rad: f32,
    imu: Sample,
    servos: [Feedback; 19],
    policy_end_s: f64,
}

#[derive(Serialize)]
struct Tick {
    #[serde(flatten)]
    reading: Reading,
    target: Units,
    retry: [bool; 19],
    delivery: [Delivery; 3],
}

#[derive(Default, Serialize)]
struct Report {
    passed: bool,
    error: Option<String>,
    shutdown_error: Option<String>,
    release_verified: bool,
    verified_off: [bool; 19],
    arm_attempted: bool,
    all_torque_enabled: bool,
    preview: Option<Plan>,
    plan: Option<Plan>,
    preflight: Vec<Option<Reading>>,
    preflight_warnings: BTreeMap<String, usize>,
    confirmation_warnings: Vec<String>,
    confirmation_feedback: Option<[Feedback; 19]>,
    ticks: Vec<Tick>,
    settled: Vec<Units>,
}

impl Report {
    fn check_or_warn(&mut self, armed: bool, check: Result<()>) -> Result<()> {
        if armed {
            return check;
        }
        if let Err(e) = check {
            self.warn(self.preflight.len(), format!("{e:#}"));
        }
        Ok(())
    }

    fn warn(&mut self, tick: usize, message: String) {
        let count = self.preflight_warnings.entry(message.clone()).or_default();
        if *count == 0 {
            eprintln!(
                "\x1b[33mWARNING preflight tick {tick}: {message}. Continuing diagnostics.\x1b[0m"
            );
        }
        *count += 1;
    }
}

// Count only the final three distinct replies after the hold (or resend) began.
// Median travel in the correct direction must also pass on both strokes.
fn endpoint(
    ticks: &[Tick],
    h: &Hardware,
    previous: Option<Units>,
    direction: Units,
) -> Result<(Units, [bool; 19])> {
    let window = &ticks[ticks.len() - HOLD..];
    let first = &window[0];
    let mut pose = [0; 19];
    let mut failed = [false; 19];
    for (b, motors) in h.buses.iter().enumerate() {
        for m in motors {
            let i = m.index;
            let mut stamp = f64::INFINITY;
            let mut samples = [0; 3];
            let mut n = 0;
            for t in window.iter().rev() {
                let f = t.reading.servos[i];
                if f.position_s <= first.delivery[b].finish_s {
                    break;
                }
                if f.position_s < stamp {
                    samples[n] = f.position.context("missing hold reading")?;
                    stamp = f.position_s;
                    n += 1;
                    if n == 3 {
                        break;
                    }
                }
            }
            ensure!(n == 3, "ID {} has insufficient fresh hold samples", m.id);
            samples.sort_unstable();
            pose[i] = samples[1];
            let target = first.target[i];
            failed[i] = samples.iter().any(|v| v.abs_diff(target) > TOLERANCE);
            if let Some(prior) = previous {
                let sign = (target as i32 - direction[i] as i32).signum();
                let travel = (pose[i] as i32 - prior[i] as i32) * sign;
                failed[i] |= travel < i32::from(TRAVEL - TOLERANCE);
            }
        }
    }
    Ok((pose, failed))
}

fn check_rate(first: &Reading, last: &Reading) -> Result<()> {
    let dt = last.imu.quaternion_s - first.imu.quaternion_s;
    let hz = last.imu.count.saturating_sub(first.imu.count) as f64 / dt;
    ensure!(
        (160.0..=240.0).contains(&hz),
        "IMU rate {hz:.1} Hz outside 160–240 Hz"
    );
    Ok(())
}

struct Fixture<'a, 'b> {
    robot: &'a mut Real<'b>,
    policy: &'a mut Walk,
    report: &'a mut Report,
    stop: &'a Arc<AtomicBool>,
    command: [f32; 3],
}

impl Fixture<'_, '_> {
    fn now(&self) -> f64 {
        self.robot.origin.elapsed().as_secs_f64()
    }

    fn unarmed_feedback(&mut self, after_confirmation: bool) -> Result<Snapshot> {
        ensure!(!self.stop.load(Ordering::Acquire), "interrupted");
        let s = self.robot.snapshot()?;
        if after_confirmation {
            self.report.confirmation_feedback = s.hardware.map(|d| d.servos);
        }
        check_snapshot(&s, Some(self.robot.h), &self.policy.c, false, false)?;
        Ok(s)
    }

    fn read(&mut self, armed: bool, tick_s: f64) -> Result<Reading> {
        let s = self.robot.snapshot()?;
        let hw = s.hardware.context("missing physical feedback")?;
        let checks = (|| -> Result<()> {
            check_snapshot(&s, Some(self.robot.h), &self.policy.c, armed, false)?;
            let previous = if armed {
                self.report.ticks.last().map(|t| &t.reading)
            } else {
                self.report.preflight.last().and_then(Option::as_ref)
            };
            if let Some(prev) = previous {
                ensure!(
                    tick_s - prev.tick_s <= self.deadline(),
                    "control tick exceeded deadline"
                );
                ensure!(
                    hw.imu.count > prev.imu.count
                        && hw.imu.quaternion_s > prev.imu.quaternion_s
                        && hw.imu.gyro_s > prev.imu.gyro_s,
                    "no fresh IMU sample"
                );
            }
            ensure!(
                hw.imu.max_sample_gap_s <= 0.05,
                "IMU acquisition gap exceeded 50 ms"
            );
            Ok(())
        })();
        self.report.check_or_warn(armed, checks)?;
        self.policy.step(&s.observation, self.command)?;
        Ok(Reading {
            tick_s,
            observation_s: s.observation_time_s,
            tilt_rad: s.observation.tilt()?,
            servos: hw.servos,
            imu: hw.imu,
            policy_end_s: self.now(),
        })
    }

    fn deadline(&self) -> f64 {
        PERIOD + self.robot.h.timing.max_cycle_overrun_s
    }

    fn finish(&self, start: f64) -> Result<()> {
        let remaining = start + PERIOD - self.now();
        if remaining > 0. {
            thread::sleep(Duration::from_secs_f64(remaining));
        }
        ensure!(!self.stop.load(Ordering::Acquire), "interrupted");
        Ok(())
    }

    fn wait_for_feedback(&mut self) -> Result<()> {
        let end = self.now() + 5.;
        loop {
            match self.unarmed_feedback(false) {
                Ok(_) => return Ok(()),
                Err(_) if self.now() < end && !self.stop.load(Ordering::Acquire) => {
                    thread::sleep(Duration::from_millis(10))
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn preflight(&mut self) -> Result<()> {
        for message in &self.robot.buses.startup_findings {
            self.report.warn(0, message.clone());
        }
        if !self.robot.buses.startup_findings.is_empty() {
            println!(
                "Incomplete scan. Support WR2. Torque state is unknown. No motor writes during diagnostics. The Pi will rescan before motion."
            );
        }
        if let Err(e) = self.wait_for_feedback() {
            self.report.warn(0, e.to_string());
        }
        println!("Checking 1,500 read-only ticks at 50 Hz. Findings are diagnostic only.");
        for i in 0..PREFLIGHT {
            ensure!(
                !self.stop.load(Ordering::Acquire),
                "preflight interrupted or device worker stopped"
            );
            let start = self.now();
            let reading = match self.read(false, start) {
                Ok(r) => Some(r),
                Err(e) => {
                    self.report.warn(i, format!("{e:#}"));
                    None
                }
            };
            self.report.preflight.push(reading);
            if self.now() - start > self.deadline() {
                self.report.warn(i, "policy cycle exceeded deadline".into());
            }
            self.finish(start)?;
        }
        let mut readings = self.report.preflight.iter().flatten();
        if let (Some(first), Some(last)) = (readings.next(), readings.next_back()) {
            if let Err(e) = check_rate(first, last) {
                self.report.warn(PREFLIGHT - 1, e.to_string());
            }
        } else {
            self.report
                .warn(PREFLIGHT - 1, "insufficient samples for IMU rate".into());
        }
        println!(
            "Preflight finished with {} findings. Checking current feedback before arming.",
            self.report.preflight_warnings.values().sum::<usize>()
        );
        self.policy
            .reset(self.policy.c.quantize(self.robot.h.standing));
        self.robot
            .buses
            .recheck_before_motion(self.robot.h, self.stop)?;
        self.wait_for_feedback()
            .context("live feedback unavailable before motion")
    }

    fn current_plan(&mut self, after_confirmation: bool) -> Result<(Plan, f64)> {
        let snap = self.unarmed_feedback(after_confirmation)?;
        let d = snap.hardware.context("missing arm feedback")?;
        Ok((
            Plan::make(self.robot.h, &d.servos)?,
            snap.observation_time_s,
        ))
    }

    fn tick(&mut self, plan: &Plan, target: Units, retry: [bool; 19]) -> Result<()> {
        ensure!(!self.stop.load(Ordering::Acquire), "interrupted");
        let reading = self.read(true, self.now())?;
        let start = reading.tick_s;
        let prev = self.report.ticks.last().map_or(plan.start, |t| t.target);
        for m in self.robot.h.buses.iter().flatten() {
            let i = m.index;
            let raw = reading.servos[i].position.context("missing encoder")?;
            ensure!(
                raw.abs_diff(plan.start[i]) <= TRAVEL + TOLERANCE,
                "ID {} outside fixture excursion",
                m.id
            );
            ensure!(
                (m.low..=m.high).contains(&target[i])
                    && target[i].abs_diff(prev[i]) <= 1
                    && (!retry[i] || prev == target),
                "invalid fixture command on ID {}",
                m.id
            );
        }
        let expires = (start + self.deadline()).min(
            reading.imu.gyro_s.min(reading.imu.quaternion_s)
                + self.robot.h.timing.max_imu_age_s.min(0.05),
        );
        let delivery = self.robot.buses.fixture_batch(target, expires, retry)?;
        let seq = self.report.ticks.len();
        self.report.ticks.push(Tick {
            reading,
            target,
            retry,
            delivery,
        });
        for (b, d) in delivery.iter().enumerate() {
            let expected = self.robot.h.buses[b]
                .iter()
                .filter(|m| retry[m.index] || prev[m.index] != target[m.index])
                .count();
            ensure!(
                d.sequence == seq as u64
                    && d.writes as usize == expected
                    && d.finish_s - d.submit_s <= PERIOD,
                "missing, partial or late delivery on {} at tick {seq}",
                ROLES[b]
            );
        }
        ensure!(
            self.now() - start <= self.deadline(),
            "delivery cycle exceeded deadline"
        );
        self.finish(start)
    }

    fn countdown(&self, preview: &Plan) -> Result<()> {
        println!("POWERED FIXTURE TEST — all 19 servos, including right elbow ID 42");
        println!("ID    joint                    measured    hold     out    return");
        for m in self.robot.h.buses.iter().flatten() {
            let i = m.index;
            println!(
                "{:2}    {:24} {:6} {:8} {:7} {:8}",
                m.id,
                self.policy.c.actuator_names[i],
                preview.measured[i],
                preview.start[i],
                preview.out[i],
                preview.start[i]
            );
        }
        println!(
            "Keep WR2 suspended, both feet unloaded and limbs clear. Keep the physical power cutoff in reach."
        );
        println!(
            "Up to 1.2 degrees initial correction, 2.4 degrees out and back, then torque release. Up to three 1 s same-target retries per hold. Support limbs through release."
        );
        for seconds in (1..=5).rev() {
            ensure!(
                io::stdin().is_terminal() && !self.stop.load(Ordering::Acquire),
                "delivery cancelled before torque enable"
            );
            println!("Automatic fixture stroke in {seconds} s. Press Ctrl-C to cancel.");
            io::stdout().flush()?;
            thread::sleep(Duration::from_secs(1));
        }
        Ok(())
    }

    fn exercise(&mut self) -> Result<()> {
        self.preflight()?;
        let (plan, stamp) = loop {
            let (preview, _) = self
                .current_plan(false)
                .context("live check before delivery preview")?;
            self.report.preview = Some(preview);
            self.countdown(&preview)?;
            let (candidate, stamp) = self
                .current_plan(true)
                .context("live check after delivery countdown")?;
            match preview.confirm(self.robot.h, &self.policy.c, candidate) {
                Ok(plan) => {
                    for m in self.robot.h.buses.iter().flatten() {
                        let i = m.index;
                        if plan.out[i] != candidate.out[i] {
                            let message = format!(
                                "{} (ID {}) crossed midpoint from {} to {} units. Keeping previewed direction, hold {}, target {} instead of {}.",
                                self.policy.c.actuator_names[i],
                                m.id,
                                preview.measured[i],
                                plan.measured[i],
                                plan.start[i],
                                plan.out[i],
                                candidate.out[i]
                            );
                            eprintln!("\x1b[33mWARNING {message}\x1b[0m");
                            self.report.confirmation_warnings.push(message);
                        }
                    }
                    break (plan, stamp);
                }
                Err(e) => {
                    let message = format!(
                        "{e}. Torque remains off. Refreshing targets and restarting the countdown."
                    );
                    eprintln!("\x1b[33mWARNING {message}\x1b[0m");
                    self.report.confirmation_warnings.push(message);
                }
            }
        };
        self.report.plan = Some(plan);
        ensure!(
            io::stdin().is_terminal() && !self.stop.load(Ordering::Acquire),
            "interrupted before torque enable"
        );
        let age = self.now() - stamp;
        ensure!(
            age < PERIOD,
            "Delivery feedback is {:.2} ms old (limit {:.0} ms). No torque enabled",
            age * 1000.,
            PERIOD * 1000.
        );
        self.report.arm_attempted = true;
        self.robot.buses.arm(plan.start)?;
        self.report.all_torque_enabled = true;
        for stage in 0..3 {
            if stage != 0 {
                for j in 1..=TRAVEL {
                    let offset = if stage == 1 { j } else { TRAVEL - j };
                    self.tick(&plan, plan.target(offset), [false; 19])?;
                }
            }
            let target = if stage == 1 { plan.out } else { plan.start };
            let mut retry = [false; 19];
            for attempt in 0..=RETRIES {
                for n in 0..HOLD {
                    self.tick(&plan, target, if n == 0 { retry } else { [false; 19] })?;
                }
                let direction = if stage == 1 { plan.start } else { plan.out };
                let (pose, failed) = endpoint(
                    &self.report.ticks,
                    self.robot.h,
                    self.report.settled.last().copied(),
                    direction,
                )?;
                if !failed.contains(&true) {
                    self.report.settled.push(pose);
                    break;
                }
                if attempt == RETRIES {
                    let names: Vec<_> = failed
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| **v)
                        .map(|(i, _)| &self.policy.c.actuator_names[i])
                        .collect();
                    anyhow::bail!("hold {stage} failed after {RETRIES} retries: {names:?}");
                }
                retry = failed;
            }
        }
        check_rate(
            &self.report.ticks[0].reading,
            &self.report.ticks.last().unwrap().reading,
        )
    }
}

pub(super) fn walk_preflight(
    robot: &mut Real,
    policy: &mut Walk,
    stop: &Arc<AtomicBool>,
    command: [f32; 3],
    path: &Path,
) -> Result<()> {
    let file = File::create_new(path)?;
    let mut report = Report::default();
    let check = Fixture {
        robot,
        policy,
        report: &mut report,
        stop,
        command,
    }
    .preflight();
    #[derive(Serialize)]
    struct Preflight {
        readings: Vec<Option<Reading>>,
        warnings: BTreeMap<String, usize>,
    }
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(
        &mut writer,
        &Preflight {
            readings: report.preflight,
            warnings: report.preflight_warnings,
        },
    )?;
    writer.flush()?;
    check
}

pub fn run(h: &Hardware, mut policy: Walk, stop: Arc<AtomicBool>, path: &Path) -> Result<()> {
    ensure!(
        matches!(h.spi, SpiConfig::Icm { .. }) && h.imu.calibrated(h.spi),
        "delivery requires calibrated ICM and measured axes"
    );
    let file = File::create_new(path)?;
    let mut report = Report {
        preflight: Vec::with_capacity(PREFLIGHT),
        ticks: Vec::with_capacity(620),
        settled: Vec::with_capacity(3),
        ..Default::default()
    };
    let mut robot = match Real::connect(
        h,
        &policy.c,
        Instant::now(),
        stop.clone(),
        super::Startup::Attended,
    ) {
        Ok(robot) => robot,
        Err(error) => {
            eprintln!("No arming attempted. Startup failed before motion.");
            report.error = Some(format!("Startup stopped before arming. {error:#}"));
            serde_json::to_writer(file, &report)?;
            return Err(error);
        }
    };
    let result = Fixture {
        robot: &mut robot,
        policy: &mut policy,
        report: &mut report,
        stop: &stop,
        command: [0.; 3],
    }
    .exercise();
    // All serial owners unload first, regardless of the initiating fault.
    let close = robot.close(false);
    report.verified_off = robot.buses.verified_off();
    report.release_verified = report.arm_attempted && report.verified_off.iter().all(|v| *v);
    report.error = result.as_ref().err().map(|e| format!("{e:#}"));
    report.shutdown_error = close.as_ref().err().map(|e| format!("{e:#}"));
    report.passed = result.is_ok() && close.is_ok() && report.release_verified;
    if !report.arm_attempted {
        eprintln!("No arming attempted. No delivery stroke was sent.");
    } else if !report.release_verified {
        eprintln!("TORQUE RELEASE UNVERIFIED. Support WR2 and cut motor power now.");
    } else if report.release_verified {
        println!("All 19 servos verified torque OFF.");
    }
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(&mut writer, &report)?;
    writer.flush()?;
    close?;
    result?;
    ensure!(report.passed, "delivery qualification incomplete");
    println!("Small-stroke delivery passed. General timing qualification unchanged.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robot::safety_tests::setup;

    #[test]
    fn repeated_preflight_findings_warn_but_powered_failures_stop() -> Result<()> {
        let mut report = Report::default();
        for _ in 0..2 {
            report.check_or_warn(false, Err(anyhow::anyhow!("no fresh IMU sample")))?;
        }
        assert_eq!(report.preflight_warnings["no fresh IMU sample"], 2);
        assert!(
            report
                .check_or_warn(true, Err(anyhow::anyhow!("no fresh IMU sample")))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn stroke_stays_in_range_and_preserves_reviewed_direction() -> Result<()> {
        let (c, h, s) = setup();
        let mut f = s.hardware.unwrap().servos;
        assert!(Plan::make(&h, &f).is_err());
        for entry in &mut f {
            entry.health[2] = Some(0);
        }
        f[1].position = Some(998);
        let p = Plan::make(&h, &f)?;
        assert_eq!(p.target(0), p.start);
        assert_eq!(p.target(10), p.out);
        assert_eq!(p.out[1], 988);
        for offset in 1..=10 {
            let a = p.target(offset - 1);
            let b = p.target(offset);
            assert!((0..19).all(|i| a[i].abs_diff(b[i]) == 1));
        }
        // The direction with the most free travel changed but +10 remains legal.
        f[0].position = Some(501);
        let changed = Plan::make(&h, &f)?;
        assert_eq!(changed.out[0], 491);
        assert_eq!(p.confirm(&h, &c, changed)?.out[0], 511);
        f[0].position = Some(492);
        let error = p
            .confirm(&h, &c, Plan::make(&h, &f)?)
            .unwrap_err()
            .to_string();
        assert!(error.contains("ID 0") && error.contains("500 to 492"));
        Ok(())
    }

    #[test]
    fn right_knee_confirmation_uses_approved_stroke_or_requires_new_review() -> Result<()> {
        let (c, mut h, s) = setup();
        let mut f = s.hardware.unwrap().servos;
        for v in &mut f {
            v.health[2] = Some(0);
        }
        let i = h.buses[1][3].index;
        h.buses[1][3].id = 23;
        h.buses[1][3].low = 150;
        h.buses[1][3].high = 525;
        f[i].position = Some(337);
        let preview = Plan::make(&h, &f)?;
        for raw in [337, 338, 339, 342] {
            f[i].position = Some(raw);
            let plan = preview.confirm(&h, &c, Plan::make(&h, &f)?)?;
            assert_eq!(plan.start[i], raw);
            assert_eq!(plan.out[i], raw + 10);
        }
        h.buses[1][3].low = 327;
        h.buses[1][3].high = 347;
        f[i].position = Some(338);
        assert!(preview.confirm(&h, &c, Plan::make(&h, &f)?).is_err());
        Ok(())
    }

    #[test]
    fn rejects_overlarge_arm_correction_and_short_range() {
        let (_, mut h, s) = setup();
        let mut f = s.hardware.unwrap().servos;
        for entry in &mut f {
            entry.health[2] = Some(0);
        }
        h.buses[0][0].low = 506;
        assert!(Plan::make(&h, &f).is_err());
        h.buses[0][0].low = 495;
        h.buses[0][0].high = 505;
        assert!(Plan::make(&h, &f).is_err());
    }

    #[test]
    fn endpoint_needs_distinct_replies_and_signed_travel() -> Result<()> {
        let (_, h, s) = setup();
        let hw = s.hardware.unwrap();
        let mut ticks: Vec<_> = (0..HOLD)
            .map(|n| {
                let now = n as f64 * PERIOD;
                let mut servos = hw.servos;
                for f in &mut servos {
                    f.position_s = now;
                    f.position = Some(510);
                }
                Tick {
                    reading: Reading {
                        servos,
                        imu: hw.imu,
                        tilt_rad: 0.,
                        tick_s: now,
                        observation_s: now,
                        policy_end_s: now,
                    },
                    target: [510; 19],
                    retry: [false; 19],
                    delivery: [Delivery {
                        sequence: n as u64,
                        submit_s: now,
                        start_s: now,
                        finish_s: now + 0.001,
                        writes: 0,
                    }; 3],
                }
            })
            .collect();
        let check = |v: &[Tick]| endpoint(v, &h, Some([501; 19]), [500; 19]);
        assert_eq!(check(&ticks)?.1, [false; 19]);
        for tick in &mut ticks {
            tick.reading.servos[12].position = Some(505);
        }
        // Within five of the target, but only four units of measured travel.
        let failed = check(&ticks)?.1;
        assert!(failed[12]);
        assert_eq!(failed.iter().filter(|x| **x).count(), 1);
        for tick in &mut ticks {
            tick.reading.servos[12].position_s = 0.01;
        }
        assert!(check(&ticks).is_err());
        Ok(())
    }
}
